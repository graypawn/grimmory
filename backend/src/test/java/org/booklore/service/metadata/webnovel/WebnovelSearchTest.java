package org.booklore.service.metadata.webnovel;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import tools.jackson.databind.json.JsonMapper;

import java.util.List;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

import static org.assertj.core.api.Assertions.assertThat;

class WebnovelSearchTest {
    private final WebnovelSearch search = new WebnovelSearch(null, JsonMapper.builder().build());

    @Test
    void readsKakaoGenreOnlyFromMatchedNovels() throws Exception {
        String json = """
                {"result":{"list":[
                  {"title":"절대회귀","authors":"다른 작가","category_uid":11,"series_id":1,"sub_category":"현판"},
                  {"title":"절대회귀","authors":"장영훈","category_uid":11,"series_id":2,"sub_category":"무협"}]}}
                """;
        assertThat(search.kakaoCandidates(json, "절대회귀", List.of("장영훈")).genres()).containsExactly("무협");
        assertThat(search.kakaoCandidates(json, "절대회귀", List.of("다른 작가")).genres()).isEmpty();
    }

    @Test
    void readsMunpiaGenreAndTagWithoutUsingTheSynopsis() throws Exception {
        String json = """
                {"result":{"searchNovelTabDtos":[
                  {"title":"작품","author":"작가","novelId":1,"mainGenre":"판타지","subGenre":"무협","tag":[]},
                  {"title":"다른 작품","author":"작가","novelId":2,"mainGenre":"판타지","tag":["#무협"]},
                  {"title":"마지막 작품","author":"작가","novelId":3,"mainGenre":"판타지","story":"무협","tag":["무협풍"]}]}}
                """;
        assertThat(search.munpiaCandidates(json, "작품", List.of("작가")).genres()).containsExactly("무협");
        assertThat(search.munpiaCandidates(json, "다른 작품", List.of("작가")).genres()).containsExactly("무협");
        assertThat(search.munpiaCandidates(json, "마지막 작품", List.of("작가")).genres()).isEmpty();
    }

    @Test
    void readsNovelpiaGenreTags() throws Exception {
        String json = """
                {"status":200,"list":[{"novel_no":9,"novel_name":"작품","writer_nick":"작가",
                   "main_genre":1,"novel_genre_arr":["판타지","무협"]}]}
                """;
        assertThat(search.novelpiaCandidates(json, "작품", List.of("작가")).genres()).containsExactly("무협");
    }

    @ParameterizedTest
    @ValueSource(strings = {"대체역사", "아카데미"})
    void readsCanonicalGenresFromAPlatformGenreOrExactTag(String genre) throws Exception {
        String json = """
                {"result":{"searchNovelTabDtos":[
                  {"title":"첫 작품","author":"작가","novelId":1,"mainGenre":"%s"},
                  {"title":"둘째 작품","author":"작가","novelId":2,"tag":["#%s"]},
                  {"title":"셋째 작품","author":"작가","novelId":3,"tag":["%s풍"]}]}}
                """.formatted(genre, genre, genre);
        assertThat(search.munpiaCandidates(json, "첫 작품", List.of("작가")).genres()).containsExactly(genre);
        assertThat(search.munpiaCandidates(json, "둘째 작품", List.of("작가")).genres()).containsExactly(genre);
        assertThat(search.munpiaCandidates(json, "셋째 작품", List.of("작가")).genres()).isEmpty();
    }

    @ParameterizedTest
    @CsvSource({"주식,경제/투자", "금융,경제/투자", "경제,경제/투자", "투자가,경제/투자", "투자,경제/투자",
            "버튜버,인터넷방송", "인터넷방송,인터넷방송", "스트리머,인터넷방송", "BJ,인터넷방송",
            "bj,인터넷방송", "방송,인터넷방송"})
    void mapsPlatformGenreAndTagAliasesToTheirCanonicalGenres(String label, String genre) throws Exception {
        String json = """
                {"result":{"searchNovelTabDtos":[
                  {"title":"첫 작품","author":"작가","novelId":1,"mainGenre":"%s"},
                  {"title":"둘째 작품","author":"작가","novelId":2,"tag":["#%s"]},
                  {"title":"셋째 작품","author":"작가","novelId":3,"tag":["%s풍"]}]}}
                """.formatted(label, label, label);
        assertThat(search.munpiaCandidates(json, "첫 작품", List.of("작가")).genres()).containsExactly(genre);
        assertThat(search.munpiaCandidates(json, "둘째 작품", List.of("작가")).genres()).containsExactly(genre);
        assertThat(search.munpiaCandidates(json, "셋째 작품", List.of("작가")).genres()).isEmpty();
    }

    @Test
    @SuppressWarnings("unchecked")
    void readsOnlyTheNaverWorksOwnGenre() throws Exception {
        HttpClient client = mock(HttpClient.class);
        HttpResponse<String> response = mock(HttpResponse.class);
        when(response.statusCode()).thenReturn(200);
        String catalog = "<a href='/novel/categoryProductList.series?genreCode=206'>무협</a>";
        when(response.body()).thenReturn(
                "<ul><li class='info_lst'><a href='?genreCode=202'>판타지</a></li></ul>" + catalog,
                "<ul><li class='info_lst'>" + catalog + "</li></ul>");
        when(client.send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class))).thenReturn(response);
        var service = new WebnovelSearch(client, JsonMapper.builder().build());

        assertThat(service.naverDetailGenres("webnovel:naver-series:100")).isEmpty();
        assertThat(service.naverDetailGenres("webnovel:naver-series:200")).containsExactly("무협");
    }

    @Test
    void selectsOnlyMatchingNovelAndAuthor() throws Exception {
        String json = """
                {"result":{"list":[
                  {"title":"달빛조각사","authors":"남희성","category_uid":11,"series_id":29226849},
                  {"title":"달빛조각사","authors":"남희성","category_uid":10,"series_id":47196143},
                  {"title":"달빛조각사 [단행본]","authors":"남희성","category_uid":11,"series_id":9}]}}
                """;
        assertThat(search.parseKakao(json, "달빛조각사", List.of("남희성")))
                .containsExactly("webnovel:kakao:29226849");
    }

    @Test
    void rejectsMismatchedAuthorsAndEbooks() throws Exception {
        String json = """
                {"result":{"searchNovelTabDtos":[
                  {"title":"전지적 독자 시점","author":"싱숑","novelId":104753,"ebook":false},
                  {"title":"전지적 독자 시점","author":"다른사람","novelId":1,"ebook":false},
                  {"title":"전지적 독자 시점","author":"싱숑","novelId":2,"ebook":true}]}}
                """;
        assertThat(search.parseMunpia(json, "전지적 독자 시점", List.of("싱숑")))
                .containsExactly("webnovel:munpia:104753");
    }

    @Test
    void parsesNaverSearchTitlesAndWriters() throws Exception {
        String html = """
                <ul class="lst_list"><li><a class="pic"><img alt="전지적 독자 시점"></a>
                <div class="cont"><h3><a href="/novel/detail.series?productNo=3400123">전지적 독자 시점 (총 1068화)</a></h3>
                <span class="author">싱숑</span></div></li></ul>
                """;
        assertThat(search.parseNaver(html, "전지적 독자 시점", List.of("싱숑")))
                .containsExactly("webnovel:naver-series:3400123");
    }

    @Test
    void parsesNovelpiaSearchResults() throws Exception {
        String json = """
                {"status":200,"list":[{"novel_no":433986,"novel_name":"랭커들이 집착하는 대장장이가 되었다","writer_nick":"수입참치"}]}
                """;
        assertThat(search.parseNovelpia(json, "랭커들이 집착하는 대장장이가 되었다", List.of("수입참치")))
                .containsExactly("webnovel:novelpia:433986");
    }

    @Test
    void choosesSerialOverVolumeAndRemembersTheVolumeId() throws Exception {
        String json = """
                {"result":{"list":[
                  {"title":"달빛조각사 [단행본]","authors":"남희성","category_uid":11,"series_id":9,"operator_property":{"is_book":true}},
                  {"title":"달빛조각사","authors":"남희성","category_uid":11,"series_id":10,"operator_property":{"is_book":false}}]}}
                """;
        var result = search.kakaoCandidates(json, "달빛조각사", List.of("남희성"));
        assertThat(result.selected()).contains("webnovel:kakao:10");
        assertThat(result.ebookTags()).containsExactly("webnovel:kakao:9");
    }

    @Test
    void choosesVolumeWhenNoSerialIsPresent() throws Exception {
        String json = """
                {"result":{"searchNovelTabDtos":[
                  {"title":"전지적 독자 시점 [D]","author":"싱숑","novelId":256726,"ebook":true}]}}
                """;
        var result = search.munpiaCandidates(json, "전지적 독자 시점", List.of("싱숑"));
        assertThat(result.selected()).contains("webnovel:munpia:256726");
    }

    @Test
    void matchesWhenLibraryTitleItselfHasVolumeSuffix() throws Exception {
        String json = """
                {"result":{"list":[
                  {"title":"달빛조각사","authors":"남희성","category_uid":11,"series_id":10,"operator_property":{"is_book":false}}]}}
                """;
        assertThat(search.kakaoCandidates(json, "달빛조각사 [단행본]", List.of("남희성")).selected())
                .contains("webnovel:kakao:10");
    }

    @Test
    void prefersTheNaverSerialAndRecognizesTheExistingVolume() throws Exception {
        String html = """
                <ul class="lst_list">
                  <li><a class="pic"><img alt="전지적 독자 시점 [단행본]"></a><h3><a href="/novel/detail.series?productNo=6020546"></a></h3><span class="author">싱숑</span></li>
                  <li><a class="pic"><img alt="전지적 독자 시점"></a><h3><a href="/novel/detail.series?productNo=3400123"></a></h3><span class="author">싱숑</span></li>
                </ul>
                """;
        var candidates = search.naverCandidates(html, "전지적 독자 시점", List.of("싱숑"));
        assertThat(candidates.selected()).contains("webnovel:naver-series:3400123");
        assertThat(candidates.ebookTags()).containsExactly("webnovel:naver-series:6020546");
    }

    @Test
    void leavesAmbiguousSerialMatchesUnselected() throws Exception {
        String json = """
                {"result":{"searchNovelTabDtos":[
                  {"title":"작품","author":"작가","novelId":1,"ebook":false},
                  {"title":"작품","author":"작가","novelId":2,"ebook":false},
                  {"title":"작품 [D]","author":"작가","novelId":3,"ebook":true}]}}
                """;
        assertThat(search.munpiaCandidates(json, "작품", List.of("작가")).selected()).isEmpty();
    }

    @Test
    void matchesKoreanAuthorWithOrWithoutHanjaSuffix() throws Exception {
        String bare = """
                {"result":{"searchNovelTabDtos":[{"title":"작품","author":"취랑","novelId":1,"ebook":false}]}}
                """;
        String withHanja = """
                {"result":{"searchNovelTabDtos":[{"title":"작품","author":"취랑(醉郞)","novelId":1,"ebook":false}]}}
                """;
        assertThat(search.parseMunpia(bare, "작품", List.of("취랑(醉郞)"))).containsExactly("webnovel:munpia:1");
        assertThat(search.parseMunpia(withHanja, "작품", List.of("취랑"))).containsExactly("webnovel:munpia:1");
        assertThat(search.parseMunpia(withHanja, "작품", List.of("취랑(別名)"))).isEmpty();
        assertThat(search.parseMunpia(bare, "작품", List.of("취랑(다른필명)"))).isEmpty();
    }

    @Test
    @SuppressWarnings("unchecked")
    void limitsMunpiaSearchToFirstTenResultsAndPrefersSerial() throws Exception {
        HttpClient client = mock(HttpClient.class);
        HttpResponse<String> response = mock(HttpResponse.class);
        when(response.statusCode()).thenReturn(200);
        when(response.body()).thenReturn("""
                {"result":{"hasNext":true,"searchNovelTabDtos":[
                    {"title":"작품 [D]","author":"작가","novelId":2,"ebook":true},
                    {"title":"작품","author":"작가","novelId":1,"ebook":false}]}}
                """);
        when(client.send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class))).thenReturn(response);

        var service = new WebnovelSearch(client, JsonMapper.builder().build());
        var result = service.search(WebnovelSearch.Platform.MUNPIA, "작품", List.of("작가"));

        assertThat(result.selected()).contains("webnovel:munpia:1");
        assertThat(result.ebookTags()).containsExactly("webnovel:munpia:2");
        verify(client, times(1)).send(argThat(request ->
                request.uri().getRawQuery().contains("tab=NOVEL")
                        && request.uri().getRawQuery().contains("size=10&page=0")
                        && request.uri().getRawQuery().contains("page=0")), any(HttpResponse.BodyHandler.class));
    }

    @Test
    @SuppressWarnings("unchecked")
    void naverChecksAtMostTenResultsAndDoesNotFollowNextPage() throws Exception {
        HttpClient client = mock(HttpClient.class);
        HttpResponse<String> response = mock(HttpResponse.class);
        when(response.statusCode()).thenReturn(200);
        String ordinary = "<li><a class='pic'><img alt='다른 작품'></a><h3><a href='/novel/detail.series?productNo=1'></a></h3><span class='author'>다른 작가</span></li>";
        String eleventh = "<li><a class='pic'><img alt='작품'></a><h3><a href='/novel/detail.series?productNo=2'></a></h3><span class='author'>작가</span></li>";
        when(response.body()).thenReturn("<ul class='lst_list'>" + ordinary.repeat(10) + eleventh
                + "</ul><span class='next'><a href='?page=2'>next</a></span>");
        when(client.send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class))).thenReturn(response);

        var service = new WebnovelSearch(client, JsonMapper.builder().build());
        assertThat(service.search(WebnovelSearch.Platform.NAVER_SERIES, "작품", List.of("작가")).selected()).isEmpty();
        verify(client, times(1)).send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class));
    }

    @ParameterizedTest
    @ValueSource(strings = {"절대회귀 (1-466)", "절대회귀(絶對回歸)", "절대회귀(絶對回歸) (1-466)"})
    @SuppressWarnings("unchecked")
    void omitsLibraryTitleAnnotationsFromThePlatformQueryAndMatch(String libraryTitle) throws Exception {
        HttpClient client = mock(HttpClient.class);
        HttpResponse<String> response = mock(HttpResponse.class);
        when(response.statusCode()).thenReturn(200);
        when(response.body()).thenReturn("""
                {"result":{"searchNovelTabDtos":[
                    {"title":"절대회귀","author":"장영훈","novelId":1,"mainGenre":"무협"}]}}
                """);
        when(client.send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class))).thenReturn(response);

        var service = new WebnovelSearch(client, JsonMapper.builder().build());
        var result = service.search(WebnovelSearch.Platform.MUNPIA, libraryTitle, List.of("장영훈"));

        assertThat(result.genres()).containsExactly("무협");
        verify(client).send(argThat(request -> request.uri().getQuery().endsWith("query=절대회귀")),
                any(HttpResponse.BodyHandler.class));
    }

    @Test
    @SuppressWarnings("unchecked")
    void kakaoSearchesOnlyTenWebnovelResultsAndDoesNotFollowNextPage() throws Exception {
        HttpClient client = mock(HttpClient.class);
        HttpResponse<String> response = mock(HttpResponse.class);
        when(response.statusCode()).thenReturn(200);
        when(response.body()).thenReturn("""
                {"result":{"is_end":false,"list":[
                    {"title":"작품","authors":"작가","category_uid":11,"series_id":1}]}}
                """);
        when(client.send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class))).thenReturn(response);

        var service = new WebnovelSearch(client, JsonMapper.builder().build());
        assertThat(service.search(WebnovelSearch.Platform.KAKAO, "작품", List.of("작가")).selected())
                .contains("webnovel:kakao:1");
        verify(client, times(1)).send(argThat(request -> request.uri().getRawQuery().contains("category_uid=11")
                && request.uri().getRawQuery().contains("size=10&page=0")), any(HttpResponse.BodyHandler.class));
    }


    @Test
    @SuppressWarnings("unchecked")
    void novelpiaChecksFirstTwentyFiveResultsWithoutFollowingNextPage() throws Exception {
        HttpClient client = mock(HttpClient.class);
        HttpResponse<String> response = mock(HttpResponse.class);
        when(response.statusCode()).thenReturn(200);
        String other = "{\"novel_no\":1,\"novel_name\":\"다른 작품\",\"writer_nick\":\"다른 작가\"},";
        String match = "{\"novel_no\":2709,\"novel_name\":\"마법 소년\",\"writer_nick\":\"안냥하세여\"}";
        when(response.body()).thenReturn("{\"status\":200,\"total_cnt\":100,\"list\":[" + other.repeat(16) + match + "]}");
        when(client.send(any(HttpRequest.class), any(HttpResponse.BodyHandler.class))).thenReturn(response);

        var service = new WebnovelSearch(client, JsonMapper.builder().build());
        assertThat(service.search(WebnovelSearch.Platform.NOVELPIA, "마법 소년", List.of("안냥하세여")).selected())
                .contains("webnovel:novelpia:2709");
        verify(client, times(1)).send(argThat(request -> request.uri().getRawQuery().contains("rows=25")
                && request.uri().getRawQuery().contains("sort_col=count_good")
                && request.uri().getRawQuery().contains("page=1")), any(HttpResponse.BodyHandler.class));
    }

    @Test
    void novelpiaIgnoresResultsAfterTwentyFive() throws Exception {
        String other = "{\"novel_no\":1,\"novel_name\":\"다른 작품\",\"writer_nick\":\"다른 작가\"},";
        String match = "{\"novel_no\":2709,\"novel_name\":\"마법 소년\",\"writer_nick\":\"안냥하세여\"}";
        String json = "{\"status\":200,\"list\":[" + other.repeat(25) + match + "]}";
        assertThat(search.novelpiaCandidates(json, "마법 소년", List.of("안냥하세여")).selected()).isEmpty();
    }
}
