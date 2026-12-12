package org.booklore.service.metadata.webnovel;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.booklore.model.dto.Book;
import org.booklore.model.dto.BookMetadata;
import org.booklore.model.dto.request.FetchMetadataRequest;
import org.booklore.model.enums.MetadataProvider;
import org.booklore.service.metadata.parser.BookParser;
import org.booklore.service.appsettings.AppSettingService;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

@Slf4j
@Service
@RequiredArgsConstructor
public class KoreanWebnovelParser implements BookParser {
    private final ObjectProvider<WebnovelRefreshService> refreshService;
    private final AppSettingService appSettingService;

    @Override
    public boolean isEnabled() {
        var settings = appSettingService.getAppSettings();
        return settings == null || settings.getMetadataProviderSettings() == null
                || settings.getMetadataProviderSettings().getKoreanWebnovel() == null
                || settings.getMetadataProviderSettings().getKoreanWebnovel().isEnabled();
    }

    @Override
    public List<BookMetadata> fetchMetadata(Book book, FetchMetadataRequest request) {
        BookMetadata metadata = fetchSelectedMetadata(book, request, true, true);
        return metadata == null ? List.of() : List.of(metadata);
    }

    public BookMetadata fetchSelectedMetadata(Book book, FetchMetadataRequest request, boolean links, boolean genres) {
        BookMetadata existing = book.getMetadata();
        if (existing == null) return null;
        BookMetadata query = existing.toBuilder()
                .title(request != null && request.getTitle() != null ? request.getTitle() : existing.getTitle())
                .authors(request != null && request.getAuthor() != null
                        ? Arrays.stream(request.getAuthor().split(",")).map(String::trim).filter(author -> !author.isEmpty()).toList()
                        : existing.getAuthors())
                .build();
        Set<String> categories = genres
                ? new HashSet<>(WebnovelGenres.fromTitle(WebnovelSearch.workTitle(query.getTitle())))
                : Set.of();
        String description = null;
        boolean needsPlatformGenres = genres && !WebnovelGenres.isComplete(categories);
        if (links) {
            WebnovelRefreshService service = refreshService.getObject();
            var result = service.searchPlatforms(query);
            if (!result.failedPlatforms().isEmpty()) {
                log.warn("Korean webnovel search failed on platforms {}", result.failedPlatforms());
            }
            description = service.mergeDescription(query, result);
            if (needsPlatformGenres) categories.addAll(service.genresFromMatches(result.found(), categories));
        } else if (needsPlatformGenres) {
            categories.addAll(refreshService.getObject().searchGenres(query, categories));
        }
        if (description == null && categories.isEmpty()) return null;
        return BookMetadata.builder()
                .provider(MetadataProvider.KoreanWebnovel)
                .title(query.getTitle())
                .authors(query.getAuthors())
                .description(description)
                .categories(categories.isEmpty() ? null : categories)
                .build();
    }

    @Override
    public BookMetadata fetchTopMetadata(Book book, FetchMetadataRequest request) {
        return fetchMetadata(book, request).stream().findFirst().orElse(null);
    }
}
