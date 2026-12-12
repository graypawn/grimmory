package org.booklore.service.metadata.webnovel;

import org.booklore.model.dto.BookMetadata;
import org.jsoup.Jsoup;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Pattern;

public final class WebnovelLinks {
    private static final String START = "<div class=\"booklore-webnovel-links\">";
    private static final Pattern BLOCK = Pattern.compile(Pattern.quote(START) + "(.*?)</div>", Pattern.DOTALL);
    private static final Pattern TAG = Pattern.compile("webnovel:(naver-series|kakao|munpia|novelpia):([0-9]+)");
    private static final Comparator<String> ID_ORDER = Comparator.comparingInt(String::length).thenComparing(Comparator.naturalOrder());
    private static final Map<String, Platform> PLATFORMS = Map.of(
            "naver-series", new Platform("네이버 시리즈", "네이버", "https://series.naver.com/novel/detail.series?productNo="),
            "kakao", new Platform("카카오페이지", "카카오", "https://page.kakao.com/content/"),
            "munpia", new Platform("문피아", "문피아", "https://novel.munpia.com/"),
            "novelpia", new Platform("노벨피아", "노벨피아", "https://novelpia.com/novel/")
    );

    private record Platform(String label, String shortLabel, String url) {}

    private WebnovelLinks() {}

    public static boolean isPlatformTag(String tag) {
        return tag != null && TAG.matcher(tag).matches();
    }

    public static Set<String> collect(BookMetadata metadata) {
        Set<String> tags = fromDescription(metadata.getDescription());
        if (metadata.getTags() != null) {
            metadata.getTags().stream().filter(WebnovelLinks::isPlatformTag).forEach(tags::add);
        }
        return tags;
    }

    public static Set<String> fromDescription(String description) {
        Set<String> tags = new HashSet<>();
        var matches = BLOCK.matcher(description == null ? "" : description);
        while (matches.find()) {
            for (var link : Jsoup.parseBodyFragment(matches.group(1)).select("a[href]")) {
                String href = link.attr("href");
                PLATFORMS.forEach((key, platform) -> {
                    if (href.startsWith(platform.url())) {
                        String tag = "webnovel:" + key + ":" + href.substring(platform.url().length());
                        if (isPlatformTag(tag)) tags.add(tag);
                    }
                });
            }
        }
        return tags;
    }

    public static boolean hasBlock(String description) {
        return description != null && BLOCK.matcher(description).find();
    }

    public static String synopsis(String description) {
        return description == null ? "" : BLOCK.matcher(description).replaceAll("");
    }

    // An empty block in a fetch result communicates that the last verified link was removed.
    public static String withLinks(String description, Set<String> tags) {
        Map<String, List<String>> byPlatform = new TreeMap<>();
        for (String tag : tags) {
            if (tag == null) continue;
            var match = TAG.matcher(tag);
            if (match.matches()) {
                byPlatform.computeIfAbsent(match.group(1), key -> new ArrayList<>()).add(match.group(2));
            }
        }

        var links = new StringBuilder();
        byPlatform.forEach((key, ids) -> {
            Platform platform = PLATFORMS.get(key);
            ids.sort(ID_ORDER);
            for (int index = 0; index < ids.size(); index++) {
                if (!links.isEmpty()) links.append(" · ");
                String label = ids.size() == 1 ? platform.label() : platform.shortLabel() + " " + (index + 1);
                links.append("<a href=\"").append(platform.url()).append(ids.get(index)).append("\">")
                        .append(label).append("</a>");
            }
        });
        return START + (links.isEmpty() ? "" : "<strong>연재처</strong> " + links) + "</div>" + synopsis(description);
    }
}
