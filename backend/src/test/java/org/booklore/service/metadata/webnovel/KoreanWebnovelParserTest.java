package org.booklore.service.metadata.webnovel;

import org.booklore.model.dto.Book;
import org.booklore.model.dto.BookMetadata;
import org.booklore.model.dto.request.FetchMetadataRequest;
import org.booklore.model.enums.MetadataProvider;
import org.booklore.service.appsettings.AppSettingService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.beans.factory.ObjectProvider;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

class KoreanWebnovelParserTest {
    @ParameterizedTest
    @ValueSource(strings = {"화산파의 제자", "무협 속으로", "선협에서 살아남기", "천마가 돌아왔다",
            "무림으로 가다", "무림맹의 제자", "무림인이 돌아왔다", "남궁세가의 막내 (1-466)",
            "제갈세가에서 보낸 하루", "무림대마왕(武林大魔王) (1-466)"})
    void returnsWuxiaFromConfiguredTitlePatterns(String title) {
        @SuppressWarnings("unchecked")
        ObjectProvider<WebnovelRefreshService> provider = mock(ObjectProvider.class);
        var refresh = mock(WebnovelRefreshService.class);
        when(provider.getObject()).thenReturn(refresh);
        var parser = new KoreanWebnovelParser(provider, mock(AppSettingService.class));
        var book = Book.builder().metadata(BookMetadata.builder().title(title).build()).build();

        var metadata = parser.fetchSelectedMetadata(book, null, false, true);
        assertThat(metadata).isNotNull();
        assertThat(metadata.getCategories()).containsExactly("무협");
        assertThat(metadata.getTitle()).isEqualTo(title);
        verify(refresh).searchGenres(any(), eq(Set.of("무협")));
    }

    @Test
    void avoidsPlatformLookupWhenAllSupportedGenresAreConfirmedByTheTitle() {
        @SuppressWarnings("unchecked")
        ObjectProvider<WebnovelRefreshService> provider = mock(ObjectProvider.class);
        var parser = new KoreanWebnovelParser(provider, mock(AppSettingService.class));
        var book = Book.builder().metadata(BookMetadata.builder().title("조선 아카데미 주식 천마의 방송")
                .authors(List.of("작가")).build()).build();

        var metadata = parser.fetchSelectedMetadata(book, null, false, true);

        assertThat(metadata.getCategories()).containsExactlyInAnyOrder("무협", "대체역사", "경제/투자", "아카데미", "인터넷방송");
        verifyNoInteractions(provider);
    }

    @ParameterizedTest
    @ValueSource(strings = {"세가 늘었다", "회귀한 검의 주인", "김세가", "가나다세가의 후계자"})
    void unconfirmedTitlesFallBackWithoutAssigningWuxia(String title) {
        @SuppressWarnings("unchecked")
        ObjectProvider<WebnovelRefreshService> provider = mock(ObjectProvider.class);
        var refresh = mock(WebnovelRefreshService.class);
        when(provider.getObject()).thenReturn(refresh);
        var parser = new KoreanWebnovelParser(provider, mock(AppSettingService.class));
        var book = Book.builder().metadata(BookMetadata.builder().title(title).build()).build();

        assertThat(parser.fetchSelectedMetadata(book, null, false, true)).isNull();
        verify(refresh).searchGenres(any(), eq(Set.of()));
    }

    @Test
    void findsOnlyTheMissingGenreOnAPlatformWithoutFetchingDescription() throws Exception {
        @SuppressWarnings("unchecked")
        ObjectProvider<WebnovelRefreshService> provider = mock(ObjectProvider.class);
        var search = mock(WebnovelSearch.class);
        var refresh = new WebnovelRefreshService(null, null, null, null, null, search, null);
        when(provider.getObject()).thenReturn(refresh);
        var naver = new WebnovelSearch.Candidates(Set.of("webnovel:naver-series:4130558"), Set.of());
        String title = "조선의 주식 아카데미 방송";
        when(search.search(WebnovelSearch.Platform.NAVER_SERIES, title, List.of("작가"))).thenReturn(naver);
        when(search.naverDetailGenres("webnovel:naver-series:4130558")).thenReturn(Set.of("무협"));
        var parser = new KoreanWebnovelParser(provider, mock(AppSettingService.class));
        var book = Book.builder().metadata(BookMetadata.builder().title(title)
                .authors(List.of("작가")).build()).build();

        var metadata = parser.fetchSelectedMetadata(book, null, false, true);

        assertThat(metadata.getCategories()).containsExactlyInAnyOrder("무협", "대체역사", "경제/투자", "아카데미", "인터넷방송");
        assertThat(metadata.getDescription()).isNull();
        verify(search).search(WebnovelSearch.Platform.NAVER_SERIES, title, List.of("작가"));
        verify(search).naverDetailGenres("webnovel:naver-series:4130558");
        verifyNoMoreInteractions(search);
    }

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
