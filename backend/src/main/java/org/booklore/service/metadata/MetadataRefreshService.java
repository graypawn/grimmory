package org.booklore.service.metadata;

import lombok.AllArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.booklore.config.security.service.AuthenticationService;
import org.booklore.exception.ApiError;
import org.booklore.mapper.BookMapper;
import org.booklore.model.MetadataUpdateContext;
import org.booklore.model.MetadataUpdateWrapper;
import org.booklore.model.dto.*;
import org.booklore.model.dto.request.FetchMetadataRequest;
import org.booklore.model.dto.request.MetadataRefreshOptions;
import org.booklore.model.dto.request.MetadataRefreshRequest;
import org.booklore.model.dto.settings.AppSettings;
import org.booklore.util.BookUtils;
import org.booklore.model.entity.BookEntity;
import org.booklore.model.entity.LibraryEntity;
import org.booklore.model.entity.MetadataFetchJobEntity;
import org.booklore.model.entity.MetadataFetchProposalEntity;
import org.booklore.model.enums.FetchedMetadataProposalStatus;
import org.booklore.model.enums.MetadataFetchTaskStatus;
import org.booklore.model.enums.MetadataProvider;
import org.booklore.model.enums.MetadataReplaceMode;
import org.booklore.model.websocket.Topic;
import org.booklore.repository.BookRepository;
import org.booklore.repository.LibraryRepository;
import org.booklore.repository.MetadataFetchJobRepository;
import org.booklore.service.NotificationService;
import org.booklore.service.appsettings.AppSettingService;
import org.booklore.service.metadata.parser.BookParser;
import org.booklore.service.metadata.webnovel.WebnovelRefreshService;
import org.booklore.service.metadata.webnovel.WebnovelLinks;
import org.booklore.service.metadata.webnovel.KoreanWebnovelParser;
import org.springframework.beans.factory.ObjectProvider;
import org.booklore.task.TaskCancellationManager;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.ObjectMapper;

import java.time.Instant;
import java.util.*;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.stream.Collectors;

import static org.booklore.model.enums.MetadataProvider.*;

@Slf4j
@AllArgsConstructor
@Service
public class MetadataRefreshService {

    private final LibraryRepository libraryRepository;
    private final MetadataFetchJobRepository metadataFetchJobRepository;
    private final BookMapper bookMapper;
    private final BookMetadataUpdater bookMetadataUpdater;
    private final NotificationService notificationService;
    private final AppSettingService appSettingService;
    private final Map<MetadataProvider, BookParser> parserMap;
    private final ObjectMapper objectMapper;
    private final BookRepository bookRepository;
    private final PlatformTransactionManager transactionManager;
    private final AuthenticationService authenticationService;
    private final TaskCancellationManager cancellationManager;
    private final ObjectProvider<WebnovelRefreshService> webnovelRefreshService;


    public void refreshMetadata(MetadataRefreshRequest request, String jobId) {
        if (request.isWebnovelPlatforms()) {
            refreshWebnovelPlatforms(request, jobId);
            return;
        }
        BookLoreUser user = authenticationService.getAuthenticatedUser();
        Long userId = user != null ? user.getId() : null;
        final Set<Long> bookIds = null;
        final int totalBooks;
        try {
            AppSettings appSettings = appSettingService.getAppSettings();

            final boolean isLibraryRefresh = request.getRefreshType() == MetadataRefreshRequest.RefreshType.LIBRARY;
            final MetadataRefreshOptions requestRefreshOptions = request.getRefreshOptions();

            final boolean useRequestOptions = requestRefreshOptions != null;
            final MetadataRefreshOptions libraryRefreshOptions = !useRequestOptions && isLibraryRefresh ? resolveMetadataRefreshOptions(request.getLibraryId(), appSettings) : null;
            final List<MetadataProvider> fixedProviders = useRequestOptions ?
                    prepareProviders(requestRefreshOptions) :
                    (isLibraryRefresh ? prepareProviders(libraryRefreshOptions) : null);

            final Set<Long> actualBookIds = getBookEntities(request);
            totalBooks = actualBookIds.size();

            MetadataRefreshOptions reviewModeOptions = requestRefreshOptions != null ?
                    requestRefreshOptions :
                    (libraryRefreshOptions != null ? libraryRefreshOptions : appSettings.getDefaultMetadataRefreshOptions());
            boolean isReviewMode = Boolean.TRUE.equals(reviewModeOptions.getReviewBeforeApply());

            MetadataFetchJobEntity task = MetadataFetchJobEntity.builder()
                    .taskId(jobId)
                    .userId(userId)
                    .status(MetadataFetchTaskStatus.IN_PROGRESS)
                    .startedAt(Instant.now())
                    .totalBooksCount(totalBooks)
                    .completedBooks(0)
                    .build();
            metadataFetchJobRepository.save(task);

            TransactionTemplate txTemplate = new TransactionTemplate(transactionManager);
            int completedCount = 0;

            for (Long bookId : actualBookIds) {
                if (cancellationManager.isTaskCancelled(jobId)) {
                    log.info("RefreshMetadataTask {} was cancelled, stopping execution", jobId);
                    cancelTask(task);
                    cancellationManager.clearCancellation(jobId);
                    return;
                }

                int finalCompletedCount = completedCount;
                txTemplate.execute(status -> {
                    BookEntity book = bookRepository.findAllWithMetadataByIds(Collections.singleton(bookId))
                            .stream().findFirst()
                            .orElseThrow(() -> ApiError.BOOK_NOT_FOUND.createException(bookId));
                    try {
                        if (book.getMetadata().areAllFieldsLocked()) {
                            log.info("Skipping locked book: {}", getBookIdentifier(book));
                            sendBatchProgressNotification(jobId, finalCompletedCount, totalBooks, "Skipped locked book: " + book.getMetadata().getTitle(), MetadataFetchTaskStatus.IN_PROGRESS, isReviewMode);
                            return null;
                        }

                        MetadataRefreshOptions refreshOptions;
                        List<MetadataProvider> providers;

                        if (useRequestOptions) {
                            refreshOptions = requestRefreshOptions;
                            providers = fixedProviders;
                        } else if (isLibraryRefresh) {
                            refreshOptions = libraryRefreshOptions;
                            providers = fixedProviders;
                        } else {
                            refreshOptions = resolveMetadataRefreshOptions(book.getLibrary().getId(), appSettings);
                            providers = prepareProviders(refreshOptions);
                        }

                        reportProgressIfNeeded(task, jobId, finalCompletedCount, totalBooks, book, isReviewMode);
                        Book mappedBook = bookMapper.toBook(book);
                        Map<MetadataProvider, BookMetadata> metadataMap = fetchMetadataForBook(providers, mappedBook, refreshOptions);
                        if (providers.contains(GoodReads)) {
                            try {
                                Thread.sleep(ThreadLocalRandom.current().nextLong(500, 1500));
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                                status.setRollbackOnly();
                                return null;
                            }
                        }
                        BookMetadata fetched = null;
                        boolean bookReviewMode = false;
                        if (refreshOptions != null) {
                            fetched = buildFetchMetadata(mappedBook.getMetadata(), book.getId(), refreshOptions, metadataMap);
                            bookReviewMode = Boolean.TRUE.equals(refreshOptions.getReviewBeforeApply());
                        }

                        if (bookReviewMode) {
                            saveProposal(task, book.getId(), fetched);
                        } else {
                            // Use the replaceMode from options - allows user to control whether to replace existing or only fill missing
                            MetadataReplaceMode replaceMode = refreshOptions.getReplaceMode() != null 
                                    ? refreshOptions.getReplaceMode() 
                                    : MetadataReplaceMode.REPLACE_MISSING;
                            boolean hasOtherCover = metadataMap.entrySet().stream()
                                    .filter(entry -> entry.getKey() != KoreanWebnovel)
                                    .map(Map.Entry::getValue)
                                    .anyMatch(metadata -> metadata.getThumbnailUrl() != null && !metadata.getThumbnailUrl().isBlank());
                            boolean refreshCover = refreshOptions.isRefreshCovers()
                                    && (!metadataMap.containsKey(KoreanWebnovel) || hasOtherCover);
                            updateBookMetadata(book, fetched, refreshCover, refreshOptions.isMergeCategories(),
                                    replaceMode);
                        }

                        sendBatchProgressNotification(jobId, finalCompletedCount + 1, totalBooks, "Processed: " + book.getMetadata().getTitle(), MetadataFetchTaskStatus.IN_PROGRESS, bookReviewMode);
                    } catch (Exception e) {
                        if (Thread.currentThread().isInterrupted()) {
                            log.info("Processing interrupted for book: {}", getBookIdentifier(book));
                            status.setRollbackOnly();
                            return null;
                        }
                        log.error("Metadata update failed for book: {}", getBookIdentifier(book), e);
                        sendBatchProgressNotification(jobId, finalCompletedCount, totalBooks, String.format("Failed to process: %s - %s", book.getMetadata().getTitle(), e.getMessage()), MetadataFetchTaskStatus.ERROR, isReviewMode);
                    }
                    bookRepository.saveAndFlush(book);
                    return null;
                });
                completedCount++;
            }

            completeTask(task, completedCount, totalBooks, isReviewMode);
            cancellationManager.clearCancellation(jobId);
            log.info("Metadata refresh task {} completed successfully", jobId);

        } catch (RuntimeException e) {
            cancellationManager.clearCancellation(jobId);
            if (e.getCause() instanceof InterruptedException) {
                log.info("Metadata refresh task {} cancelled successfully", jobId);
                return;
            }
            log.error("Fatal error during metadata refresh", e);
            int totalBooksForError = 0;
            sendBatchProgressNotification(jobId, 0, totalBooksForError, "Fatal error during metadata refresh: " + e.getMessage(), MetadataFetchTaskStatus.ERROR, false);
            throw e;
        } catch (Exception fatal) {
            cancellationManager.clearCancellation(jobId);
            log.error("Fatal error during metadata refresh", fatal);
            int totalBooksForError = bookIds != null ? bookIds.size() : 0;
            sendBatchProgressNotification(jobId, 0, totalBooksForError, "Fatal error during metadata refresh: " + fatal.getMessage(), MetadataFetchTaskStatus.ERROR, false);
            throw fatal;
        }
    }

    private void refreshWebnovelPlatforms(MetadataRefreshRequest request, String jobId) {
        BookLoreUser user = authenticationService.getAuthenticatedUser();
        Set<Long> bookIds = getBookEntities(request);
        MetadataFetchJobEntity task = MetadataFetchJobEntity.builder()
                .taskId(jobId)
                .userId(user != null ? user.getId() : null)
                .status(MetadataFetchTaskStatus.IN_PROGRESS)
                .startedAt(Instant.now())
                .totalBooksCount(bookIds.size())
                .completedBooks(0)
                .build();
        metadataFetchJobRepository.save(task);
        int completed = 0;
        boolean failed = false;
        boolean cancelled = false;
        try {
            for (Long bookId : bookIds) {
                if (cancellationManager.isTaskCancelled(jobId)) {
                    cancelTask(task);
                    cancelled = true;
                    return;
                }
                try {
                    var result = webnovelRefreshService.getObject().refresh(bookId);
                    if (!result.failedPlatforms().isEmpty()) {
                        failed = true;
                        sendBatchProgressNotification(jobId, completed, bookIds.size(),
                                "Platform search failed for book " + bookId + ": " + result.failedPlatforms(),
                                MetadataFetchTaskStatus.ERROR, false);
                    }
                } catch (Exception e) {
                    if (Thread.currentThread().isInterrupted()) {
                        Thread.currentThread().interrupt();
                        throw new IllegalStateException("Webnovel refresh interrupted", e);
                    }
                    failed = true;
                    log.warn("Webnovel refresh failed for book {}", bookId, e);
                    sendBatchProgressNotification(jobId, completed, bookIds.size(),
                            "Webnovel refresh failed for book " + bookId, MetadataFetchTaskStatus.ERROR, false);
                }
                completed++;
                task.setCompletedBooks(completed);
                metadataFetchJobRepository.save(task);
                sendBatchProgressNotification(jobId, completed, bookIds.size(),
                        "Processed book " + bookId, MetadataFetchTaskStatus.IN_PROGRESS, false);
            }
            if (failed) {
                task.setStatus(MetadataFetchTaskStatus.ERROR);
                task.setCompletedAt(Instant.now());
                metadataFetchJobRepository.save(task);
                sendBatchProgressNotification(jobId, completed, bookIds.size(),
                        "Some webnovel platform searches failed", MetadataFetchTaskStatus.ERROR, false);
                throw new IllegalStateException("Some webnovel platform searches failed");
            }
            completeTask(task, completed, bookIds.size(), false);
        } finally {
            if (!cancelled) cancellationManager.clearCancellation(jobId);
        }
    }

    MetadataRefreshOptions resolveMetadataRefreshOptions(Long libraryId, AppSettings appSettings) {
        MetadataRefreshOptions defaultOptions = appSettings.getDefaultMetadataRefreshOptions();
        List<MetadataRefreshOptions> libraryOptions = appSettings.getLibraryMetadataRefreshOptions();

        if (libraryId != null && libraryOptions != null) {
            return libraryOptions.stream()
                    .filter(options -> libraryId.equals(options.getLibraryId()))
                    .findFirst()
                    .orElse(defaultOptions);
        }

        return defaultOptions;
    }

    public Map<MetadataProvider, BookMetadata> fetchMetadataForBook(List<MetadataProvider> providers, Book book) {
        return fetchMetadataForBook(providers, book, null);
    }

    public Map<MetadataProvider, BookMetadata> fetchMetadataForBook(List<MetadataProvider> providers, Book book,
                                                                  MetadataRefreshOptions options) {
        return providers.stream()
                .map(provider -> fetchTopMetadataFromAProvider(provider, book, options))
                .filter(Objects::nonNull)
                .collect(Collectors.toMap(
                        BookMetadata::getProvider,
                        metadata -> metadata,
                        (existing, replacement) -> existing
                ));
    }

    public Map<MetadataProvider, BookMetadata> fetchMetadataForBook(List<MetadataProvider> providers, BookEntity bookEntity) {
        return fetchMetadataForBook(providers, bookMapper.toBook(bookEntity));
    }

    private void reportProgressIfNeeded(MetadataFetchJobEntity task, String taskId, int completedCount, int total, BookEntity book, boolean isReviewMode) {
        if (task == null) return;
        task.setCompletedBooks(completedCount);
        metadataFetchJobRepository.save(task);
        String message = String.format("Processing '%s'", book.getMetadata().getTitle());
        sendBatchProgressNotification(taskId, completedCount, total, message, MetadataFetchTaskStatus.IN_PROGRESS, isReviewMode);
    }

    private String getBookIdentifier(BookEntity book) {
        if (book.getPrimaryBookFile() != null && book.getPrimaryBookFile().getFileName() != null) {
            return book.getPrimaryBookFile().getFileName();
        }
        if (book.getMetadata() != null && book.getMetadata().getTitle() != null) {
            return book.getMetadata().getTitle();
        }
        return "Book ID: " + book.getId();
    }

    private void sendBatchProgressNotification(String taskId, int current, int total, String message, MetadataFetchTaskStatus status, boolean isReview) {
        notificationService.sendMessage(Topic.BOOK_METADATA_BATCH_PROGRESS, new MetadataBatchProgressNotification(taskId, current, total, message, status.name(), isReview));
    }

    private void completeTask(MetadataFetchJobEntity task, int completed, int total, boolean isReviewMode) {
        task.setStatus(MetadataFetchTaskStatus.COMPLETED);
        task.setCompletedAt(Instant.now());
        task.setCompletedBooks(completed);
        metadataFetchJobRepository.save(task);
        sendBatchProgressNotification(task.getTaskId(), completed, total, "Batch metadata fetch successfully completed!", MetadataFetchTaskStatus.COMPLETED, isReviewMode);
    }

    private void cancelTask(MetadataFetchJobEntity task) {
        task.setStatus(MetadataFetchTaskStatus.CANCELLED);
        task.setCompletedAt(Instant.now());
        metadataFetchJobRepository.save(task);
        sendBatchProgressNotification(task.getTaskId(), task.getCompletedBooks(), task.getTotalBooksCount(), "Task cancelled by user", MetadataFetchTaskStatus.CANCELLED, false);
    }

    private void saveProposal(MetadataFetchJobEntity job, Long bookId, BookMetadata metadata) throws JacksonException {
        MetadataFetchProposalEntity proposal = MetadataFetchProposalEntity.builder()
                .job(job)
                .bookId(bookId)
                .metadataJson(objectMapper.writeValueAsString(metadata))
                .status(FetchedMetadataProposalStatus.FETCHED)
                .fetchedAt(Instant.now())
                .build();
        job.getProposals().add(proposal);
    }


    public void updateBookMetadata(BookEntity bookEntity, BookMetadata metadata, boolean replaceCover, boolean mergeCategories) {
        updateBookMetadata(bookEntity, metadata, replaceCover, mergeCategories, MetadataReplaceMode.REPLACE_MISSING);
    }

    public void updateBookMetadata(BookEntity bookEntity, BookMetadata metadata, boolean replaceCover, boolean mergeCategories, MetadataReplaceMode replaceMode) {
        MetadataUpdateContext context = MetadataUpdateContext.builder()
                .bookEntity(bookEntity)
                .metadataUpdateWrapper(MetadataUpdateWrapper.builder()
                        .metadata(metadata)
                        .build())
                .updateThumbnail(replaceCover)
                .mergeCategories(mergeCategories)
                .replaceMode(replaceMode)
                .mergeMoods(true)
                .mergeTags(true)
                .build();

        updateBookMetadata(context);
    }

    public void updateBookMetadata(MetadataUpdateContext context) {
        if (context.getMetadataUpdateWrapper() != null && context.getMetadataUpdateWrapper().getMetadata() != null) {
            bookMetadataUpdater.setBookMetadata(context);

            Book book = bookMapper.toBookWithDescription(context.getBookEntity(), true);
            
            BookLoreUser user = authenticationService.getAuthenticatedUser();
            if (user != null && book.getShelves() != null) {
                book.setShelves(filterShelvesByUserId(book.getShelves(), user.getId()));
            }
            
            notificationService.sendMessage(Topic.BOOK_METADATA_UPDATE, book);
        }
    }

    public List<MetadataProvider> prepareProviders(MetadataRefreshOptions refreshOptions) {
        Set<MetadataProvider> allProviders = EnumSet.noneOf(MetadataProvider.class);
        allProviders.addAll(getAllProvidersUsingIndividualFields(refreshOptions));
        allProviders.remove(KoreanWebnovel);
        if ((fetchWebnovelLinks(refreshOptions) || fetchWebnovelGenres(refreshOptions))
                && isProviderEnabled(KoreanWebnovel)) {
            allProviders.add(KoreanWebnovel);
        }
        return new ArrayList<>(allProviders);
    }

    protected Set<MetadataProvider> getAllProvidersUsingIndividualFields(MetadataRefreshOptions refreshOptions) {
        MetadataRefreshOptions.FieldOptions fieldOptions = refreshOptions.getFieldOptions();
        Set<MetadataProvider> uniqueProviders = EnumSet.noneOf(MetadataProvider.class);

        if (fieldOptions != null) {
            addProviderToSet(fieldOptions.getTitle(), uniqueProviders);
            addProviderToSet(fieldOptions.getSubtitle(), uniqueProviders);
            addProviderToSet(fieldOptions.getDescription(), uniqueProviders);
            addProviderToSet(fieldOptions.getAuthors(), uniqueProviders);
            addProviderToSet(fieldOptions.getPublisher(), uniqueProviders);
            addProviderToSet(fieldOptions.getPublishedDate(), uniqueProviders);
            addProviderToSet(fieldOptions.getSeriesName(), uniqueProviders);
            addProviderToSet(fieldOptions.getSeriesNumber(), uniqueProviders);
            addProviderToSet(fieldOptions.getSeriesTotal(), uniqueProviders);
            addProviderToSet(fieldOptions.getIsbn13(), uniqueProviders);
            addProviderToSet(fieldOptions.getIsbn10(), uniqueProviders);
            addProviderToSet(fieldOptions.getLanguage(), uniqueProviders);
            addProviderToSet(fieldOptions.getCategories(), uniqueProviders);
            addProviderToSet(fieldOptions.getCover(), uniqueProviders);
            addProviderToSet(fieldOptions.getPageCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getOpenlibraryId(), uniqueProviders);
            addProviderToSet(fieldOptions.getAsin(), uniqueProviders);
            addProviderToSet(fieldOptions.getGoodreadsId(), uniqueProviders);
            addProviderToSet(fieldOptions.getComicvineId(), uniqueProviders);
            addProviderToSet(fieldOptions.getHardcoverId(), uniqueProviders);
            addProviderToSet(fieldOptions.getGoogleId(), uniqueProviders);
            addProviderToSet(fieldOptions.getLubimyczytacId(), uniqueProviders);
            addProviderToSet(fieldOptions.getAmazonRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getAmazonReviewCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getGoodreadsRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getGoodreadsReviewCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getHardcoverRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getHardcoverReviewCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getLubimyczytacRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getRanobedbId(), uniqueProviders);
            addProviderToSet(fieldOptions.getRanobedbRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getAudibleId(), uniqueProviders);
            addProviderToSet(fieldOptions.getAudibleRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getAudibleReviewCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getApplebooksId(), uniqueProviders);
            addProviderToSet(fieldOptions.getApplebooksRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getApplebooksReviewCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getDoubanId(), uniqueProviders);
            addProviderToSet(fieldOptions.getDoubanRating(), uniqueProviders);
            addProviderToSet(fieldOptions.getDoubanReviewCount(), uniqueProviders);
            addProviderToSet(fieldOptions.getMoods(), uniqueProviders);
            addProviderToSet(fieldOptions.getTags(), uniqueProviders);
        }

        return uniqueProviders;
    }

    private boolean isWebnovelSelected(MetadataRefreshOptions options) {
        return options.isKoreanWebnovelProvider()
                || (options.getFieldOptions() != null
                && (isProviderSelected(options.getFieldOptions().getDescription(), KoreanWebnovel)
                || isProviderSelected(options.getFieldOptions().getTags(), KoreanWebnovel)));
    }

    private boolean fetchWebnovelLinks(MetadataRefreshOptions options) {
        return isWebnovelSelected(options)
                && (options.getEnabledFields() == null || options.getEnabledFields().isDescription());
    }

    private boolean fetchWebnovelGenres(MetadataRefreshOptions options) {
        return (options.getEnabledFields() == null || options.getEnabledFields().isCategories())
                && isProviderSelected(genreProviders(options), KoreanWebnovel);
    }

    private MetadataRefreshOptions.FieldProvider genreProviders(MetadataRefreshOptions options) {
        var providers = options.getFieldOptions() == null ? null : options.getFieldOptions().getCategories();
        Integer priority = options.getKoreanWebnovelGenrePriority();
        if (priority == null || priority < 1 || priority > 4) return providers;

        return MetadataRefreshOptions.FieldProvider.builder()
                .p1(priority == 1 ? KoreanWebnovel : providers == null ? null : providers.getP1())
                .p2(priority == 2 ? KoreanWebnovel : providers == null ? null : providers.getP2())
                .p3(priority == 3 ? KoreanWebnovel : providers == null ? null : providers.getP3())
                .p4(priority == 4 ? KoreanWebnovel : providers == null ? null : providers.getP4())
                .build();
    }

    private boolean isProviderSelected(MetadataRefreshOptions.FieldProvider field, MetadataProvider provider) {
        return field != null && (provider == field.getP1() || provider == field.getP2()
                || provider == field.getP3() || provider == field.getP4());
    }

    protected void addProviderToSet(MetadataRefreshOptions.FieldProvider fieldProvider, Set<MetadataProvider> providerSet) {
        if (fieldProvider != null) {
            if (fieldProvider.getP1() != null && isProviderEnabled(fieldProvider.getP1())) providerSet.add(fieldProvider.getP1());
            if (fieldProvider.getP2() != null && isProviderEnabled(fieldProvider.getP2())) providerSet.add(fieldProvider.getP2());
            if (fieldProvider.getP3() != null && isProviderEnabled(fieldProvider.getP3())) providerSet.add(fieldProvider.getP3());
            if (fieldProvider.getP4() != null && isProviderEnabled(fieldProvider.getP4())) providerSet.add(fieldProvider.getP4());
        }
    }

    protected boolean isProviderEnabled(MetadataProvider provider) {
        var parser = parserMap.get(provider);

        return parser != null && parser.isEnabled();
    }

    public BookMetadata fetchTopMetadataFromAProvider(MetadataProvider provider, Book book) {
        return fetchTopMetadataFromAProvider(provider, book, null);
    }

    private BookMetadata fetchTopMetadataFromAProvider(MetadataProvider provider, Book book, MetadataRefreshOptions options) {
        var parser = getParser(provider);

        if (!parser.isEnabled()) {
            return null;
        }

        var request = buildFetchMetadataRequestFromBook(book);
        if (options != null && parser instanceof KoreanWebnovelParser webnovel) {
            return webnovel.fetchSelectedMetadata(book, request, fetchWebnovelLinks(options), fetchWebnovelGenres(options));
        }
        return parser.fetchTopMetadata(book, request);
    }

    private BookParser getParser(MetadataProvider provider) {
        BookParser parser = parserMap.get(provider);
        if (parser == null) {
            throw ApiError.METADATA_SOURCE_NOT_IMPLEMENT_OR_DOES_NOT_EXIST.createException();
        }
        return parser;
    }

    private FetchMetadataRequest buildFetchMetadataRequestFromBook(Book book) {
        BookMetadata metadata = book.getMetadata();
        if (metadata == null) {
            return FetchMetadataRequest.builder()
                    .bookId(book.getId())
                    .build();
        }
        String isbn = metadata.getIsbn13();
        if (isbn == null || isbn.isBlank()) {
            isbn = metadata.getIsbn10();
        }
        return FetchMetadataRequest.builder()
                .isbn(isbn)
                .asin(metadata.getAsin())
                .author(metadata.getAuthors() != null ? String.join(", ", metadata.getAuthors()) : null)
                .title(metadata.getTitle())
                .bookId(book.getId())
                .build();
    }

    public BookMetadata buildFetchMetadata(BookMetadata existingMetadata, Long bookId, MetadataRefreshOptions refreshOptions, Map<MetadataProvider, BookMetadata> metadataMap) {
        BookMetadata metadata = BookMetadata.builder().bookId(bookId).build();

        MetadataRefreshOptions.FieldOptions fieldOptions = refreshOptions.getFieldOptions();
        if (fieldOptions == null) {
            fieldOptions = new MetadataRefreshOptions.FieldOptions();
        }

        MetadataRefreshOptions.EnabledFields enabledFields = refreshOptions.getEnabledFields();
        if (enabledFields == null) {
            enabledFields = new MetadataRefreshOptions.EnabledFields();
        }
        
        MetadataReplaceMode replaceMode = refreshOptions.getReplaceMode();
        boolean isReplaceAll = replaceMode == MetadataReplaceMode.REPLACE_ALL;

        if (enabledFields.isTitle()) {
            metadata.setTitle(resolveFieldAsString(metadataMap, fieldOptions.getTitle(), BookMetadata::getTitle));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setTitle(existingMetadata.getTitle());
        }
        
        if (enabledFields.isSubtitle()) {
            metadata.setSubtitle(resolveFieldAsString(metadataMap, fieldOptions.getSubtitle(), BookMetadata::getSubtitle));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setSubtitle(existingMetadata.getSubtitle());
        }
        
        if (enabledFields.isDescription()) {
            metadata.setDescription(resolveFieldAsString(metadataMap, fieldOptions.getDescription(),
                    source -> source.getProvider() == KoreanWebnovel ? null : source.getDescription()));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setDescription(existingMetadata.getDescription());
        }
        
        if (enabledFields.isAuthors()) {
            metadata.setAuthors(resolveFieldAsList(metadataMap, fieldOptions.getAuthors(), BookMetadata::getAuthors));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAuthors(existingMetadata.getAuthors());
        }
        
        if (enabledFields.isPublisher()) {
            metadata.setPublisher(resolveFieldAsString(metadataMap, fieldOptions.getPublisher(), BookMetadata::getPublisher));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setPublisher(existingMetadata.getPublisher());
        }
        
        if (enabledFields.isPublishedDate()) {
            metadata.setPublishedDate(resolveField(metadataMap, fieldOptions.getPublishedDate(), BookMetadata::getPublishedDate));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setPublishedDate(existingMetadata.getPublishedDate());
        }
        
        if (enabledFields.isSeriesName()) {
            metadata.setSeriesName(resolveFieldAsString(metadataMap, fieldOptions.getSeriesName(), BookMetadata::getSeriesName));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setSeriesName(existingMetadata.getSeriesName());
        }
        
        if (enabledFields.isSeriesNumber()) {
            metadata.setSeriesNumber(resolveField(metadataMap, fieldOptions.getSeriesNumber(), BookMetadata::getSeriesNumber));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setSeriesNumber(existingMetadata.getSeriesNumber());
        }
        
        if (enabledFields.isSeriesTotal()) {
            metadata.setSeriesTotal(resolveFieldAsInteger(metadataMap, fieldOptions.getSeriesTotal(), BookMetadata::getSeriesTotal));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setSeriesTotal(existingMetadata.getSeriesTotal());
        }
        
        if (enabledFields.isIsbn13()) {
            metadata.setIsbn13(resolveFieldAsString(metadataMap, fieldOptions.getIsbn13(), BookMetadata::getIsbn13));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setIsbn13(existingMetadata.getIsbn13());
        }
        
        if (enabledFields.isIsbn10()) {
            metadata.setIsbn10(resolveFieldAsString(metadataMap, fieldOptions.getIsbn10(), BookMetadata::getIsbn10));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setIsbn10(existingMetadata.getIsbn10());
        }
        
        if (enabledFields.isLanguage()) {
            metadata.setLanguage(resolveFieldAsString(metadataMap, fieldOptions.getLanguage(), BookMetadata::getLanguage));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setLanguage(existingMetadata.getLanguage());
        }
        
        if (enabledFields.isPageCount()) {
            metadata.setPageCount(resolveFieldAsInteger(metadataMap, fieldOptions.getPageCount(), BookMetadata::getPageCount));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setPageCount(existingMetadata.getPageCount());
        }
        
        if (enabledFields.isCover()) {
            metadata.setThumbnailUrl(resolveFieldAsString(metadataMap, fieldOptions.getCover(), BookMetadata::getThumbnailUrl));
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setThumbnailUrl(existingMetadata.getThumbnailUrl());
        }
        if (enabledFields.isAmazonRating()) {
            if (metadataMap.containsKey(Amazon)) {
                metadata.setAmazonRating(metadataMap.get(Amazon).getAmazonRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAmazonRating(existingMetadata.getAmazonRating());
        }

        if (enabledFields.isAmazonReviewCount()) {
            if (metadataMap.containsKey(Amazon)) {
                metadata.setAmazonReviewCount(metadataMap.get(Amazon).getAmazonReviewCount());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAmazonReviewCount(existingMetadata.getAmazonReviewCount());
        }

        if (enabledFields.isGoodreadsRating()) {
            if (metadataMap.containsKey(GoodReads)) {
                metadata.setGoodreadsRating(metadataMap.get(GoodReads).getGoodreadsRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setGoodreadsRating(existingMetadata.getGoodreadsRating());
        }

        if (enabledFields.isGoodreadsReviewCount()) {
            if (metadataMap.containsKey(GoodReads)) {
                metadata.setGoodreadsReviewCount(metadataMap.get(GoodReads).getGoodreadsReviewCount());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setGoodreadsReviewCount(existingMetadata.getGoodreadsReviewCount());
        }

        if (enabledFields.isHardcoverRating()) {
            if (metadataMap.containsKey(Hardcover)) {
                metadata.setHardcoverRating(metadataMap.get(Hardcover).getHardcoverRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setHardcoverRating(existingMetadata.getHardcoverRating());
        }

        if (enabledFields.isHardcoverReviewCount()) {
            if (metadataMap.containsKey(Hardcover)) {
                metadata.setHardcoverReviewCount(metadataMap.get(Hardcover).getHardcoverReviewCount());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setHardcoverReviewCount(existingMetadata.getHardcoverReviewCount());
        }

        if (enabledFields.isOpenlibraryId()) {
            if (metadataMap.containsKey(OpenLibrary)) {
                metadata.setOpenlibraryId(metadataMap.get(OpenLibrary).getOpenlibraryId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setOpenlibraryId(existingMetadata.getOpenlibraryId());
        }

        if (enabledFields.isAsin()) {
            if (metadataMap.containsKey(Amazon)) {
                metadata.setAsin(metadataMap.get(Amazon).getAsin());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAsin(existingMetadata.getAsin());
        }
        if (enabledFields.isGoodreadsId()) {
            if (metadataMap.containsKey(GoodReads)) {
                metadata.setGoodreadsId(metadataMap.get(GoodReads).getGoodreadsId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setGoodreadsId(existingMetadata.getGoodreadsId());
        }

        if (enabledFields.isHardcoverId()) {
            if (metadataMap.containsKey(Hardcover)) {
                metadata.setHardcoverId(metadataMap.get(Hardcover).getHardcoverId());
                metadata.setHardcoverBookId(metadataMap.get(Hardcover).getHardcoverBookId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setHardcoverId(existingMetadata.getHardcoverId());
            metadata.setHardcoverBookId(existingMetadata.getHardcoverBookId());
        }

        if (enabledFields.isGoogleId()) {
            if (metadataMap.containsKey(Google)) {
                metadata.setGoogleId(metadataMap.get(Google).getGoogleId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setGoogleId(existingMetadata.getGoogleId());
        }

        if (enabledFields.isComicvineId()) {
            if (metadataMap.containsKey(Comicvine)) {
                metadata.setComicvineId(metadataMap.get(Comicvine).getComicvineId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setComicvineId(existingMetadata.getComicvineId());
        }

        if (metadataMap.containsKey(Comicvine) && metadataMap.get(Comicvine).getComicMetadata() != null) {
            metadata.setComicMetadata(metadataMap.get(Comicvine).getComicMetadata());
        }

        if (enabledFields.isLubimyczytacId()) {
            if (metadataMap.containsKey(Lubimyczytac)) {
                metadata.setLubimyczytacId(metadataMap.get(Lubimyczytac).getLubimyczytacId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setLubimyczytacId(existingMetadata.getLubimyczytacId());
        }

        if (enabledFields.isLubimyczytacRating()) {
            if (metadataMap.containsKey(Lubimyczytac)) {
                metadata.setLubimyczytacRating(metadataMap.get(Lubimyczytac).getLubimyczytacRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setLubimyczytacRating(existingMetadata.getLubimyczytacRating());
        }

        if (enabledFields.isRanobedbId()) {
            if (metadataMap.containsKey(Ranobedb)) {
                metadata.setRanobedbId(metadataMap.get(Ranobedb).getRanobedbId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setRanobedbId(existingMetadata.getRanobedbId());
        }

        if (enabledFields.isRanobedbRating()) {
            if (metadataMap.containsKey(Ranobedb)) {
                metadata.setRanobedbRating(metadataMap.get(Ranobedb).getRanobedbRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setRanobedbRating(existingMetadata.getRanobedbRating());
        }

        if (enabledFields.isAudibleId()) {
            if (metadataMap.containsKey(Audible)) {
                metadata.setAudibleId(metadataMap.get(Audible).getAudibleId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAudibleId(existingMetadata.getAudibleId());
        }

        if (enabledFields.isAudibleRating()) {
            if (metadataMap.containsKey(Audible)) {
                metadata.setAudibleRating(metadataMap.get(Audible).getAudibleRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAudibleRating(existingMetadata.getAudibleRating());
        }

        if (enabledFields.isAudibleReviewCount()) {
            if (metadataMap.containsKey(Audible)) {
                metadata.setAudibleReviewCount(metadataMap.get(Audible).getAudibleReviewCount());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setAudibleReviewCount(existingMetadata.getAudibleReviewCount());
        }

        if (enabledFields.isApplebooksId()) {
            if (metadataMap.containsKey(AppleBooks)) {
                metadata.setApplebooksId(metadataMap.get(AppleBooks).getApplebooksId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setApplebooksId(existingMetadata.getApplebooksId());
        }

        if (enabledFields.isApplebooksRating()) {
            if (metadataMap.containsKey(AppleBooks)) {
                metadata.setApplebooksRating(metadataMap.get(AppleBooks).getApplebooksRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setApplebooksRating(existingMetadata.getApplebooksRating());
        }

        if (enabledFields.isApplebooksReviewCount()) {
            if (metadataMap.containsKey(AppleBooks)) {
                metadata.setApplebooksReviewCount(metadataMap.get(AppleBooks).getApplebooksReviewCount());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setApplebooksReviewCount(existingMetadata.getApplebooksReviewCount());
        }

        if (enabledFields.isDoubanId()) {
            if (metadataMap.containsKey(Douban)) {
                metadata.setDoubanId(metadataMap.get(Douban).getDoubanId());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setDoubanId(existingMetadata.getDoubanId());
        }

        if (enabledFields.isDoubanRating()) {
            if (metadataMap.containsKey(Douban)) {
                metadata.setDoubanRating(metadataMap.get(Douban).getDoubanRating());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setDoubanRating(existingMetadata.getDoubanRating());
        }

        if (enabledFields.isDoubanReviewCount()) {
            if (metadataMap.containsKey(Douban)) {
                metadata.setDoubanReviewCount(metadataMap.get(Douban).getDoubanReviewCount());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setDoubanReviewCount(existingMetadata.getDoubanReviewCount());
        }

        if (enabledFields.isMoods()) {
            if (metadataMap.containsKey(Hardcover)) {
                metadata.setMoods(metadataMap.get(Hardcover).getMoods());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setMoods(existingMetadata.getMoods());
        }

        if (enabledFields.isTags()) {
            if (metadataMap.containsKey(Hardcover)) {
                metadata.setTags(metadataMap.get(Hardcover).getTags());
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setTags(existingMetadata.getTags());
        }

        if (enabledFields.isCategories()) {
            var genreProviders = genreProviders(refreshOptions);
            if (refreshOptions.isMergeCategories()) {
                var categories = getAllCategories(metadataMap, genreProviders, BookMetadata::getCategories);
                if (!categories.isEmpty() || !isProviderSelected(genreProviders, KoreanWebnovel)) {
                    metadata.setCategories(categories);
                }
            } else {
                metadata.setCategories(resolveFieldAsSet(metadataMap, genreProviders, BookMetadata::getCategories));
            }
        } else if (isReplaceAll && existingMetadata != null) {
            metadata.setCategories(existingMetadata.getCategories());
        }

        List<BookReview> allReviews = metadataMap.values().stream()
                .filter(Objects::nonNull)
                .flatMap(md -> Optional.ofNullable(md.getBookReviews()).stream().flatMap(Collection::stream))
                .toList();
        if (!allReviews.isEmpty()) {
            metadata.setBookReviews(allReviews);
        }

        if (existingMetadata != null) {
            // Preserve lock states from existing metadata
            metadata.setAllMetadataLocked(existingMetadata.getAllMetadataLocked());
            metadata.setTitleLocked(existingMetadata.getTitleLocked());
            metadata.setSubtitleLocked(existingMetadata.getSubtitleLocked());
            metadata.setDescriptionLocked(existingMetadata.getDescriptionLocked());
            metadata.setAuthorsLocked(existingMetadata.getAuthorsLocked());
            metadata.setPublisherLocked(existingMetadata.getPublisherLocked());
            metadata.setPublishedDateLocked(existingMetadata.getPublishedDateLocked());
            metadata.setSeriesNameLocked(existingMetadata.getSeriesNameLocked());
            metadata.setSeriesNumberLocked(existingMetadata.getSeriesNumberLocked());
            metadata.setSeriesTotalLocked(existingMetadata.getSeriesTotalLocked());
            metadata.setIsbn13Locked(existingMetadata.getIsbn13Locked());
            metadata.setIsbn10Locked(existingMetadata.getIsbn10Locked());
            metadata.setPageCountLocked(existingMetadata.getPageCountLocked());
            metadata.setLanguageLocked(existingMetadata.getLanguageLocked());
            metadata.setCoverLocked(existingMetadata.getCoverLocked());
            metadata.setAudiobookCoverLocked(existingMetadata.getAudiobookCoverLocked());
            metadata.setOpenlibraryIdLocked(existingMetadata.getOpenlibraryIdLocked());
            metadata.setAsinLocked(existingMetadata.getAsinLocked());
            metadata.setGoodreadsIdLocked(existingMetadata.getGoodreadsIdLocked());
            metadata.setComicvineIdLocked(existingMetadata.getComicvineIdLocked());
            metadata.setHardcoverIdLocked(existingMetadata.getHardcoverIdLocked());
            metadata.setHardcoverBookIdLocked(existingMetadata.getHardcoverBookIdLocked());
            metadata.setDoubanIdLocked(existingMetadata.getDoubanIdLocked());
            metadata.setGoogleIdLocked(existingMetadata.getGoogleIdLocked());
            metadata.setLubimyczytacIdLocked(existingMetadata.getLubimyczytacIdLocked());
            metadata.setLubimyczytacRatingLocked(existingMetadata.getLubimyczytacRatingLocked());
            metadata.setRanobedbIdLocked(existingMetadata.getRanobedbIdLocked());
            metadata.setRanobedbRatingLocked(existingMetadata.getRanobedbRatingLocked());
            metadata.setAudibleIdLocked(existingMetadata.getAudibleIdLocked());
            metadata.setAudibleRatingLocked(existingMetadata.getAudibleRatingLocked());
            metadata.setAudibleReviewCountLocked(existingMetadata.getAudibleReviewCountLocked());
            metadata.setAmazonRatingLocked(existingMetadata.getAmazonRatingLocked());
            metadata.setAmazonReviewCountLocked(existingMetadata.getAmazonReviewCountLocked());
            metadata.setGoodreadsRatingLocked(existingMetadata.getGoodreadsRatingLocked());
            metadata.setGoodreadsReviewCountLocked(existingMetadata.getGoodreadsReviewCountLocked());
            metadata.setHardcoverRatingLocked(existingMetadata.getHardcoverRatingLocked());
            metadata.setHardcoverReviewCountLocked(existingMetadata.getHardcoverReviewCountLocked());
            metadata.setDoubanRatingLocked(existingMetadata.getDoubanRatingLocked());
            metadata.setDoubanReviewCountLocked(existingMetadata.getDoubanReviewCountLocked());
            metadata.setApplebooksIdLocked(existingMetadata.getApplebooksIdLocked());
            metadata.setApplebooksRatingLocked(existingMetadata.getApplebooksRatingLocked());
            metadata.setApplebooksReviewCountLocked(existingMetadata.getApplebooksReviewCountLocked());
            metadata.setExternalUrlLocked(existingMetadata.getExternalUrlLocked());
            metadata.setCategoriesLocked(existingMetadata.getCategoriesLocked());
            metadata.setMoodsLocked(existingMetadata.getMoodsLocked());
            metadata.setTagsLocked(existingMetadata.getTagsLocked());
            metadata.setReviewsLocked(existingMetadata.getReviewsLocked());
            metadata.setNarratorLocked(existingMetadata.getNarratorLocked());
            metadata.setAbridgedLocked(existingMetadata.getAbridgedLocked());
            metadata.setAgeRatingLocked(existingMetadata.getAgeRatingLocked());
            metadata.setContentRatingLocked(existingMetadata.getContentRatingLocked());

            // Fall back to existing values for fields not resolved from providers
            if (metadata.getTitle() == null) metadata.setTitle(existingMetadata.getTitle());
            if (metadata.getSubtitle() == null) metadata.setSubtitle(existingMetadata.getSubtitle());
            if (metadata.getDescription() == null) metadata.setDescription(existingMetadata.getDescription());
            if (metadata.getAuthors() == null) metadata.setAuthors(existingMetadata.getAuthors());
            if (metadata.getPublisher() == null) metadata.setPublisher(existingMetadata.getPublisher());
            if (metadata.getPublishedDate() == null) metadata.setPublishedDate(existingMetadata.getPublishedDate());
            if (metadata.getSeriesName() == null) metadata.setSeriesName(existingMetadata.getSeriesName());
            if (metadata.getSeriesNumber() == null) metadata.setSeriesNumber(existingMetadata.getSeriesNumber());
            if (metadata.getSeriesTotal() == null) metadata.setSeriesTotal(existingMetadata.getSeriesTotal());
            if (metadata.getIsbn13() == null) metadata.setIsbn13(existingMetadata.getIsbn13());
            if (metadata.getIsbn10() == null) metadata.setIsbn10(existingMetadata.getIsbn10());
            if (metadata.getLanguage() == null) metadata.setLanguage(existingMetadata.getLanguage());
            if (metadata.getPageCount() == null) metadata.setPageCount(existingMetadata.getPageCount());
            if (metadata.getThumbnailUrl() == null) metadata.setThumbnailUrl(existingMetadata.getThumbnailUrl());
            if (metadata.getCategories() == null) metadata.setCategories(existingMetadata.getCategories());
            if (metadata.getMoods() == null) metadata.setMoods(existingMetadata.getMoods());
            if (metadata.getTags() == null) metadata.setTags(existingMetadata.getTags());
        }

        if (enabledFields.isDescription()) {
            BookMetadata webnovel = isWebnovelSelected(refreshOptions) ? metadataMap.get(KoreanWebnovel) : null;
            String platformDescription = webnovel == null ? null : webnovel.getDescription();
            String existingDescription = existingMetadata == null ? null : existingMetadata.getDescription();
            if (WebnovelLinks.hasBlock(platformDescription)) {
                String synopsis = metadata.getDescription() == null ? existingDescription : metadata.getDescription();
                metadata.setDescription(WebnovelLinks.withLinks(synopsis, WebnovelLinks.fromDescription(platformDescription)));
            } else if (metadata.getDescription() != null && WebnovelLinks.hasBlock(existingDescription)) {
                metadata.setDescription(WebnovelLinks.withLinks(metadata.getDescription(), WebnovelLinks.collect(existingMetadata)));
            }
        }

        return metadata;
    }

    protected <T > T resolveField(Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, Function < BookMetadata, T > extractor) {
        return resolveFieldWithProviders(metadataMap, fieldProvider, extractor, Objects::nonNull);
    }

    protected Integer resolveFieldAsInteger (Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, Function < BookMetadata, Integer > fieldValueExtractor){
        return resolveFieldWithProviders(metadataMap, fieldProvider, fieldValueExtractor, Objects::nonNull);
    }

    protected String resolveFieldAsString (Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, FieldValueExtractor fieldValueExtractor){
        return resolveFieldWithProviders(metadataMap, fieldProvider, fieldValueExtractor::extract, Objects::nonNull);
    }

    protected List<String> resolveFieldAsList (Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, FieldValueExtractorList fieldValueExtractor){
        Collection<String> result = resolveFieldWithProviders(metadataMap, fieldProvider, fieldValueExtractor::extract, (value) -> value != null && !value.isEmpty());
        if (result == null) return null;
        return result instanceof List<String> list ? list : new ArrayList<>(result);
    }

    protected Set<String> resolveFieldAsSet (Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, FieldValueExtractorList fieldValueExtractor){
        Collection<String> result = resolveFieldWithProviders(metadataMap, fieldProvider, fieldValueExtractor::extract, (value) -> value != null && !value.isEmpty());
        if (result == null) return null;
        return result instanceof Set<String> set ? set : new HashSet<>(result);
    }

    private <T > T resolveFieldWithProviders(Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, Function < BookMetadata, T > extractor, Predicate < T > isValidValue) {
        if (fieldProvider == null) {
            return null;
        }
        MetadataProvider[] providers = {
                fieldProvider.getP1(),
                fieldProvider.getP2(),
                fieldProvider.getP3(),
                fieldProvider.getP4()
        };
        for (MetadataProvider provider : providers) {
            if (provider != null && metadataMap.containsKey(provider)) {
                T value = extractor.apply(metadataMap.get(provider));
                if (isValidValue.test(value)) {
                    return value;
                }
            }
        }
        return null;
    }

    Set<String> getAllCategories (Map < MetadataProvider, BookMetadata > metadataMap, MetadataRefreshOptions.FieldProvider fieldProvider, FieldValueExtractorList fieldValueExtractor){
        Set<String> uniqueCategories = new HashSet<>();
        if (fieldProvider == null) {
            return uniqueCategories;
        }

        MetadataProvider[] providers = {
                fieldProvider.getP1(),
                fieldProvider.getP2(),
                fieldProvider.getP3(),
                fieldProvider.getP4()
        };

        for (MetadataProvider provider : providers) {
            if (provider != null && metadataMap.containsKey(provider)) {
                Collection<String> extracted = fieldValueExtractor.extract(metadataMap.get(provider));
                if (extracted != null) {
                    uniqueCategories.addAll(extracted);
                }
            }
        }

        return uniqueCategories;
    }

    protected Set<Long> getBookEntities (MetadataRefreshRequest request){
        MetadataRefreshRequest.RefreshType refreshType = request.getRefreshType();
        if (refreshType != MetadataRefreshRequest.RefreshType.LIBRARY && refreshType != MetadataRefreshRequest.RefreshType.BOOKS) {
            throw ApiError.INVALID_REFRESH_TYPE.createException();
        }
        return switch (refreshType) {
            case LIBRARY -> {
                LibraryEntity libraryEntity = libraryRepository.findById(request.getLibraryId()).orElseThrow(() -> ApiError.LIBRARY_NOT_FOUND.createException(request.getLibraryId()));
                yield bookRepository.findBookIdsByLibraryId(libraryEntity.getId());
            }
            case BOOKS -> request.getBookIds();
        };
    }

    private Set<Shelf> filterShelvesByUserId(Set<Shelf> shelves, Long userId) {
        return BookUtils.filterShelvesByUserId(shelves, userId);
    }
}
