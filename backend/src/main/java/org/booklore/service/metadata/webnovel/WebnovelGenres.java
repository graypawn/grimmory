package org.booklore.service.metadata.webnovel;

import org.apache.lucene.analysis.ko.KoreanTokenizer;
import org.apache.lucene.analysis.ko.dict.UserDictionary;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.analysis.tokenattributes.OffsetAttribute;

import java.io.IOException;
import java.io.StringReader;
import java.io.UncheckedIOException;
import java.text.Normalizer;
import java.util.Collection;
import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

final class WebnovelGenres {
    private static final String WUXIA = "무협";
    private static final String ALTERNATE_HISTORY = "대체역사";
    private static final String ECONOMICS_AND_INVESTMENT = "경제/투자";
    private static final String ACADEMY = "아카데미";
    private static final String INTERNET_BROADCASTING = "인터넷방송";
    private static final Map<String, Set<String>> TITLE_KEYWORDS = Map.of(
            WUXIA, Set.of("화산파", "무협", "선협", "천마", "무림"),
            ALTERNATE_HISTORY, Set.of("대영제국", "독일", "조선", "고구려", "백제",
                    "고려", "삼국지", "로마", "몽골", "소련", "오스만"),
            ECONOMICS_AND_INVESTMENT, Set.of("월스트리트", "월가", "주식", "투자", "경제", "금융"),
            ACADEMY, Set.of(ACADEMY),
            INTERNET_BROADCASTING, Set.of("인방", "버튜버", "스트리머", "방송", "bj", "스트리밍"));
    private static final Map<String, String> PLATFORM_GENRES = Map.ofEntries(
            Map.entry(WUXIA, WUXIA),
            Map.entry(ALTERNATE_HISTORY, ALTERNATE_HISTORY),
            Map.entry(ACADEMY, ACADEMY),
            Map.entry("주식", ECONOMICS_AND_INVESTMENT),
            Map.entry("금융", ECONOMICS_AND_INVESTMENT),
            Map.entry("경제", ECONOMICS_AND_INVESTMENT),
            Map.entry("투자가", ECONOMICS_AND_INVESTMENT),
            Map.entry("투자", ECONOMICS_AND_INVESTMENT),
            Map.entry("버튜버", INTERNET_BROADCASTING),
            Map.entry(INTERNET_BROADCASTING, INTERNET_BROADCASTING),
            Map.entry("스트리머", INTERNET_BROADCASTING),
            Map.entry("bj", INTERNET_BROADCASTING),
            Map.entry("방송", INTERNET_BROADCASTING));
    private static final Pattern CLAN_NAME = Pattern.compile("(?<![가-힣])[가-힣]{2}세가$");
    private static final Pattern ALTERNATE_HISTORY_YEAR = Pattern.compile("(?:1[78][0-9]{2}|19[0-3][0-9])");
    private static final Set<String> HISTORICAL_CENTURIES = Set.of("16", "17", "18", "19", "20");
    private static final Pattern CENTURY_SUFFIX = Pattern.compile("\\s*세기");
    private static final UserDictionary TITLE_DICTIONARY = titleDictionary();

    private WebnovelGenres() {}

    static Set<String> fromTitle(String title) {
        if (title == null || title.isBlank()) return Set.of();
        String normalized = Normalizer.normalize(title, Normalizer.Form.NFC);
        try (var tokenizer = new KoreanTokenizer(KoreanTokenizer.DEFAULT_TOKEN_ATTRIBUTE_FACTORY,
                TITLE_DICTIONARY, KoreanTokenizer.DecompoundMode.MIXED, false)) {
            tokenizer.setReader(new StringReader(normalized));
            var term = tokenizer.addAttribute(CharTermAttribute.class);
            var offset = tokenizer.addAttribute(OffsetAttribute.class);
            Set<String> genres = new HashSet<>();
            tokenizer.reset();
            while (tokenizer.incrementToken()) {
                String token = term.toString().toLowerCase(Locale.ROOT);
                for (var rule : TITLE_KEYWORDS.entrySet()) {
                    if (rule.getValue().contains(token)) genres.add(rule.getKey());
                }
                if (token.endsWith("세가")
                        && CLAN_NAME.matcher(normalized).region(0, offset.endOffset()).find()) {
                    genres.add(WUXIA);
                }
                if (ALTERNATE_HISTORY_YEAR.matcher(token).matches()
                        || (HISTORICAL_CENTURIES.contains(token)
                        && CENTURY_SUFFIX.matcher(normalized).region(offset.endOffset(), normalized.length()).lookingAt())) {
                    genres.add(ALTERNATE_HISTORY);
                }
            }
            tokenizer.end();
            return genres;
        } catch (IOException e) {
            throw new UncheckedIOException("Could not analyze webnovel title", e);
        }
    }

    static boolean isComplete(Set<String> genres) {
        return genres.containsAll(TITLE_KEYWORDS.keySet());
    }

    static void addPlatformLabel(Set<String> genres, String label) {
        if (label == null) return;
        String normalized = label.strip().replaceFirst("^#", "").strip().toLowerCase(Locale.ROOT);
        String genre = PLATFORM_GENRES.get(normalized);
        if (genre != null) genres.add(genre);
    }

    private static UserDictionary titleDictionary() {
        try {
            String keywords = TITLE_KEYWORDS.values().stream().flatMap(Collection::stream).distinct()
                    .collect(Collectors.joining("\n"));
            return UserDictionary.open(new StringReader(keywords + "\n세가"));
        } catch (IOException e) {
            throw new UncheckedIOException("Could not load webnovel title dictionary", e);
        }
    }
}
