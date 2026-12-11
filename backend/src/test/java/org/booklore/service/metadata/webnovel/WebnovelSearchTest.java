package org.booklore.service.metadata.webnovel;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.json.JsonMapper;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;

class WebnovelSearchTest {
    private final WebnovelSearch search = new WebnovelSearch(null, JsonMapper.builder().build());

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
}
