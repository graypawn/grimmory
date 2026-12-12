package org.booklore.service.metadata.webnovel;

import org.apache.lucene.analysis.ko.KoreanTokenizer;
import org.apache.lucene.analysis.ko.dict.UserDictionary;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.analysis.tokenattributes.OffsetAttribute;

import java.io.IOException;
import java.io.StringReader;
import java.io.UncheckedIOException;
import java.text.Normalizer;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

final class WebnovelGenres {
    private static final Map<String, String> TITLE_GENRES = Map.of(
            "화산파", "무협", "무협", "무협", "선협", "무협", "천마", "무협", "무림", "무협");
    private static final Set<String> SUPPORTED_GENRES = Set.copyOf(TITLE_GENRES.values());
    private static final Pattern CLAN_NAME = Pattern.compile("(?<![가-힣])[가-힣]{2}세가$");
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
                String token = term.toString();
                String genre = TITLE_GENRES.get(token);
                if (genre != null) genres.add(genre);
                if (token.endsWith("세가")
                        && CLAN_NAME.matcher(normalized).region(0, offset.endOffset()).find()) {
                    genres.add("무협");
                }
            }
            tokenizer.end();
            return genres;
        } catch (IOException e) {
            throw new UncheckedIOException("Could not analyze webnovel title", e);
        }
    }

    static boolean isComplete(Set<String> genres) {
        return genres.containsAll(SUPPORTED_GENRES);
    }

    static void addPlatformLabel(Set<String> genres, String label) {
        if (label == null) return;
        String normalized = label.strip().replaceFirst("^#", "").strip();
        if (SUPPORTED_GENRES.contains(normalized)) genres.add(normalized);
    }

    private static UserDictionary titleDictionary() {
        try {
            return UserDictionary.open(new StringReader(String.join("\n", TITLE_GENRES.keySet()) + "\n세가"));
        } catch (IOException e) {
            throw new UncheckedIOException("Could not load webnovel title dictionary", e);
        }
    }
}
