package org.booklore.service.metadata.parser;

import org.booklore.model.enums.MetadataProvider;
import org.jsoup.Jsoup;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.assertj.core.api.Assertions.assertThat;

class ReaderFriendParserTest {
    @ParameterizedTest
    @ValueSource(strings = {"현대판타지", "판타지", "로맨스", "무협", "로맨스판타지", "스포츠", "대체역사", "BL"})
    void importsOnlyTheWorkGenre(String genre) {
        var metadata = ReaderFriendParser.parseDetail(Jsoup.parse(page(genre)));
        assertThat(metadata.getProvider()).isEqualTo(MetadataProvider.ReaderFriend);
        assertThat(metadata.getTitle()).isEqualTo("작품 제목");
        assertThat(metadata.getAuthors()).containsExactly("작가");
        assertThat(metadata.getCategories()).containsExactly(genre);
        assertThat(metadata.getTags()).isNullOrEmpty();
    }

    @Test
    void skipsUnsupportedAndMissingGenres() {
        assertThat(ReaderFriendParser.parseDetail(Jsoup.parse(page("퓨전")))).isNull();
        assertThat(ReaderFriendParser.parseDetail(Jsoup.parse("<main><h1>작품 제목</h1></main>"))).isNull();
    }

    private String page(String genre) {
        return "<nav><a href='/novels?genre=로맨스'>로맨스</a></nav>"
                + "<main><h1>작품 제목</h1><p class='wby'><span>작가</span>"
                + "<a href='/novels?genre=" + genre + "'>" + genre + "</a></p>"
                + "<p class='tags'><span>#회귀</span></p></main>";
    }
}
