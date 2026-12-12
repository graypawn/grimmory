package org.booklore.service.metadata.webnovel;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.assertj.core.api.Assertions.assertThat;

class WebnovelGenresTest {
    @ParameterizedTest
    @ValueSource(strings = {
            "대영제국의 마지막 왕", "독일에서 온 장교", "조선의 왕", "고구려의 기병",
            "백제의 봄", "고려에서 돌아왔다", "삼국지에 떨어졌다", "로마의 시민",
            "몽골의 대칸", "소련의 마지막 날", "오스만 제국의 황제", "오스만제국의 황제",
            "1700년에 눈을 떴다", "1799년",
            "1800년", "1899년", "1900년의 봄", "1939년의 하루",
            "16세기의 장교", "17세기", "18세기", "19세기", "20세기 초", "18 세기"
    })
    void recognizesAlternateHistoryKeywordsAndYears(String title) {
        assertThat(WebnovelGenres.fromTitle(title)).containsExactly("대체역사");
    }

    @ParameterizedTest
    @ValueSource(strings = {"월스트리트의 신인", "월가에서 살아남기", "주식으로 돈 벌기",
            "투자의 신", "경제를 바꾸는 법", "금융의 제왕"})
    void recognizesEconomicsAndInvestmentTitleKeywords(String title) {
        assertThat(WebnovelGenres.fromTitle(title)).containsExactly("경제/투자");
    }

    @ParameterizedTest
    @ValueSource(strings = {"아카데미의 신입생", "마법아카데미에 입학했다"})
    void recognizesAcademyTitles(String title) {
        assertThat(WebnovelGenres.fromTitle(title)).containsExactly("아카데미");
    }

    @ParameterizedTest
    @ValueSource(strings = {"인방의 신", "버튜버가 되었다", "스트리머의 하루", "방송을 시작했다",
            "BJ의 귀환", "bj가 돌아왔다", "스트리밍의 제왕"})
    void recognizesInternetBroadcastingTitleKeywords(String title) {
        assertThat(WebnovelGenres.fromTitle(title)).containsExactly("인터넷방송");
    }

    @ParameterizedTest
    @ValueSource(strings = {"1699년", "1940년", "1999년", "2000년", "11800년", "19390년",
            "18화", "193화", "15세기", "21세기", "116세기", "20세", "16세에 돌아왔다"})
    void doesNotTreatOtherNumbersAsAlternateHistoryYears(String title) {
        assertThat(WebnovelGenres.fromTitle(title)).isEmpty();
    }
}
