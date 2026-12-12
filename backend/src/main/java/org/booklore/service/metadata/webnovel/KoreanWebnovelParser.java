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
        BookMetadata existing = book.getMetadata();
        if (existing == null) return List.of();
        BookMetadata query = existing.toBuilder()
                .title(request != null && request.getTitle() != null ? request.getTitle() : existing.getTitle())
                .authors(request != null && request.getAuthor() != null
                        ? Arrays.stream(request.getAuthor().split(",")).map(String::trim).filter(author -> !author.isEmpty()).toList()
                        : existing.getAuthors())
                .build();
        WebnovelRefreshService service = refreshService.getObject();
        var result = service.searchPlatforms(query);
        if (!result.failedPlatforms().isEmpty()) {
            log.warn("Korean webnovel search failed on platforms {}", result.failedPlatforms());
        }
        String description = service.mergeDescription(query, result);
        if (description == null) return List.of();
        return List.of(BookMetadata.builder()
                .provider(MetadataProvider.KoreanWebnovel)
                .title(query.getTitle())
                .authors(query.getAuthors())
                .description(description)
                .build());
    }

    @Override
    public BookMetadata fetchTopMetadata(Book book, FetchMetadataRequest request) {
        return fetchMetadata(book, request).stream().findFirst().orElse(null);
    }
}
