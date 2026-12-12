package org.booklore.service.metadata.webnovel;

import org.booklore.model.dto.Book;
import org.booklore.model.dto.BookMetadata;
import org.booklore.model.dto.request.FetchMetadataRequest;
import org.booklore.model.enums.MetadataProvider;
import org.booklore.service.appsettings.AppSettingService;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.ObjectProvider;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

class KoreanWebnovelParserTest {
    @Test
    void returnsPlatformLinksInDescriptionWithoutCoverAndHandlesMultipleAuthors() {
        @SuppressWarnings("unchecked")
        ObjectProvider<WebnovelRefreshService> provider = mock(ObjectProvider.class);
        var refresh = mock(WebnovelRefreshService.class);
        when(provider.getObject()).thenReturn(refresh);
        var result = new WebnovelRefreshService.SearchResult(Map.of(), Set.of(), List.of());
        when(refresh.searchPlatforms(any())).thenReturn(result);
        String description = WebnovelLinks.withLinks("<p>줄거리</p>", Set.of("webnovel:munpia:104753"));
        when(refresh.mergeDescription(any(), eq(result))).thenReturn(description);
        var parser = new KoreanWebnovelParser(provider, mock(AppSettingService.class));
        var book = Book.builder().metadata(BookMetadata.builder().title("작품").authors(List.of("작가", "공동작가"))
                .tags(Set.of()).build()).build();

        var metadata = parser.fetchTopMetadata(book, FetchMetadataRequest.builder().title("작품").author("작가, 공동작가").build());

        assertThat(metadata.getProvider()).isEqualTo(MetadataProvider.KoreanWebnovel);
        assertThat(metadata.getAuthors()).containsExactly("작가", "공동작가");
        assertThat(metadata.getTags()).isNullOrEmpty();
        assertThat(metadata.getDescription()).isEqualTo(description);
        assertThat(metadata.getThumbnailUrl()).isNull();
        verify(refresh).searchPlatforms(argThat(query -> query.getAuthors().equals(List.of("작가", "공동작가"))));
    }
}
