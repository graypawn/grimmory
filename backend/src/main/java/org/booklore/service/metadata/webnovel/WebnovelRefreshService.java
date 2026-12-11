package org.booklore.service.metadata.webnovel;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.booklore.exception.ApiError;
import org.booklore.config.security.annotation.CheckBookAccess;
import org.booklore.mapper.BookMetadataMapper;
import org.booklore.model.MetadataUpdateContext;
import org.booklore.model.MetadataUpdateWrapper;
import org.booklore.model.MetadataClearFlags;
import org.booklore.model.dto.BookMetadata;
import org.booklore.model.entity.AuthorEntity;
import org.booklore.model.entity.BookEntity;
import org.booklore.model.entity.BookMetadataEntity;
import org.booklore.model.entity.TagEntity;
import org.booklore.model.enums.MetadataReplaceMode;
import org.booklore.repository.BookMetadataRepository;
import org.booklore.repository.BookRepository;
import org.booklore.service.book.BookService;
import org.booklore.service.metadata.MetadataRefreshService;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.io.IOException;
import java.util.EnumMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

@Service
@RequiredArgsConstructor
@Slf4j
public class WebnovelRefreshService {
    private final BookService bookService;
    private final BookRepository bookRepository;
    private final BookMetadataRepository metadataRepository;
    private final BookMetadataMapper metadataMapper;
    private final MetadataRefreshService metadataRefreshService;
    private final WebnovelSearch search;
    private final PlatformTransactionManager transactionManager;

    public record RefreshResult(BookMetadata metadata, List<String> failedPlatforms) {}

    @CheckBookAccess(bookIdParam = "bookId")
    public RefreshResult refresh(Long bookId) {
        BookMetadata snapshot = bookService.getBook(bookId, false).getMetadata();
        SearchResult searchResult = searchPlatforms(snapshot);
        Map<WebnovelSearch.Platform, WebnovelSearch.Candidates> found = searchResult.found();
        Set<String> unavailable = searchResult.unavailable();

        BookMetadata result = new TransactionTemplate(transactionManager).execute(status -> {
            BookMetadataEntity metadata = metadataRepository.lockByBookId(bookId)
                    .orElseThrow(() -> ApiError.BOOK_NOT_FOUND.createException(bookId));
            BookEntity book = bookRepository.findAllWithMetadataByIds(Set.of(bookId)).stream()
                    .findFirst().orElseThrow(() -> ApiError.BOOK_NOT_FOUND.createException(bookId));
            List<String> currentAuthors = metadata.getAuthors().stream().map(AuthorEntity::getName).toList();
            if (!java.util.Objects.equals(snapshot.getTitle(), metadata.getTitle())
                    || !java.util.Objects.equals(snapshot.getAuthors(), currentAuthors)) {
                throw new IllegalStateException("Book title or authors changed during webnovel search");
            }
            if (Boolean.TRUE.equals(metadata.getTagsLocked())) {
                return metadataMapper.toBookMetadata(metadata, true);
            }
            Set<String> tags = metadata.getTags().stream().map(TagEntity::getName)
                    .collect(java.util.stream.Collectors.toCollection(HashSet::new));
            tags.removeAll(unavailable);
            mergePlatformTags(tags, found.values());
            if (!tags.equals(metadata.getTags().stream().map(TagEntity::getName).collect(java.util.stream.Collectors.toSet()))) {
                BookMetadata update = BookMetadata.builder().tags(tags).build();
                MetadataClearFlags clearFlags = new MetadataClearFlags();
                clearFlags.setTags(tags.isEmpty());
                MetadataUpdateContext context = MetadataUpdateContext.builder()
                        .bookEntity(book)
                        .metadataUpdateWrapper(MetadataUpdateWrapper.builder().metadata(update).clearFlags(clearFlags).build())
                        .replaceMode(MetadataReplaceMode.REPLACE_WHEN_PROVIDED)
                        .mergeTags(false)
                        .build();
                metadataRefreshService.updateBookMetadata(context);
            }
            return metadataMapper.toBookMetadata(metadata, true);
        });
        return new RefreshResult(result, searchResult.failedPlatforms());
    }

    public record SearchResult(Map<WebnovelSearch.Platform, WebnovelSearch.Candidates> found,
                               Set<String> unavailable, List<String> failedPlatforms) {}

    public SearchResult searchPlatforms(BookMetadata snapshot) {
        Long bookId = snapshot.getBookId();
        Map<WebnovelSearch.Platform, WebnovelSearch.Candidates> found = new EnumMap<>(WebnovelSearch.Platform.class);
        Set<String> failed = new HashSet<>();
        for (WebnovelSearch.Platform platform : WebnovelSearch.Platform.values()) {
            try {
                found.put(platform, search.search(platform, snapshot.getTitle(), snapshot.getAuthors()));
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Webnovel refresh interrupted", e);
            } catch (IOException | RuntimeException e) {
                log.warn("Webnovel search failed for {} on {}", bookId, platform, e);
                failed.add(platform.name());
            }
        }

        Set<String> unavailable = new HashSet<>();
        if (snapshot.getTitle() != null && !snapshot.getTitle().isBlank()
                && snapshot.getAuthors() != null && !snapshot.getAuthors().isEmpty() && snapshot.getTags() != null) {
            for (String tag : snapshot.getTags()) {
                WebnovelSearch.Platform platform = platformOf(tag);
                WebnovelSearch.Candidates candidates = found.get(platform);
                if (candidates == null || candidates.serialTags().contains(tag) || candidates.ebookTags().contains(tag)) continue;
                try {
                    if (search.isUnavailable(tag)) unavailable.add(tag);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IllegalStateException("Webnovel refresh interrupted", e);
                } catch (IOException | RuntimeException e) {
                    log.warn("Unable to verify webnovel link {}", tag, e);
                }
            }
        }

        return new SearchResult(found, unavailable, failed.stream().sorted().toList());
    }

    public Set<String> mergeSearchResult(Set<String> existing, SearchResult result) {
        Set<String> tags = new HashSet<>(existing == null ? Set.of() : existing);
        tags.removeAll(result.unavailable());
        mergePlatformTags(tags, result.found().values());
        return tags;
    }

    private WebnovelSearch.Platform platformOf(String tag) {
        if (tag == null) return null;
        if (tag.startsWith("webnovel:naver-series:")) return WebnovelSearch.Platform.NAVER_SERIES;
        if (tag.startsWith("webnovel:kakao:")) return WebnovelSearch.Platform.KAKAO;
        if (tag.startsWith("webnovel:munpia:")) return WebnovelSearch.Platform.MUNPIA;
        if (tag.startsWith("webnovel:novelpia:")) return WebnovelSearch.Platform.NOVELPIA;
        return null;
    }

    static void mergePlatformTags(Set<String> tags, java.util.Collection<WebnovelSearch.Candidates> results) {
        for (WebnovelSearch.Candidates candidates : results) {
            candidates.selected().ifPresent(candidate -> {
                String prefix = candidate.substring(0, candidate.lastIndexOf(':') + 1);
                Set<String> previous = tags.stream().filter(tag -> tag.startsWith(prefix))
                        .collect(java.util.stream.Collectors.toSet());
                boolean isSerial = candidates.serialTags().contains(candidate);
                if (isSerial && (candidates.ebookTags().containsAll(previous) || previous.contains(candidate))) {
                    tags.removeAll(candidates.ebookTags());
                    tags.add(candidate);
                } else if (previous.isEmpty() || previous.contains(candidate)) {
                    tags.add(candidate);
                }
            });
        }
    }
}
