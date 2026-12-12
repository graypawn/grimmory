package org.booklore.service.metadata.webnovel;

import lombok.RequiredArgsConstructor;
import org.jsoup.Jsoup;
import org.jsoup.nodes.Document;
import org.jsoup.nodes.Element;
import org.springframework.stereotype.Service;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.time.Duration;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class WebnovelSearch {
    private static final Pattern TITLE_ANNOTATIONS = Pattern.compile(
            "(?:\\s*\\((?:1\\s*-\\s*[0-9]+|\\p{IsHan}+(?:\\s+\\p{IsHan}+)*)\\))+\\s*$");
    private final HttpClient httpClient;
    private final ObjectMapper objectMapper;

    public enum Platform {
        NAVER_SERIES, KAKAO, MUNPIA, NOVELPIA
    }

    public boolean isUnavailable(String tag) throws IOException, InterruptedException {
        String[] parts = tag.split(":");
        if (parts.length != 3 || !parts[0].equals("webnovel") || !parts[2].matches("[0-9]+")) return false;
        String url = switch (parts[1]) {
            case "naver-series" -> "https://series.naver.com/novel/detail.series?productNo=" + parts[2];
            case "kakao" -> "https://page.kakao.com/content/" + parts[2];
            case "munpia" -> "https://novel.munpia.com/" + parts[2];
            case "novelpia" -> "https://novelpia.com/novel/" + parts[2];
            default -> "";
        };
        if (url.isEmpty()) return false;
        HttpRequest request = HttpRequest.newBuilder(URI.create(url)).header("User-Agent", "Mozilla/5.0")
                .timeout(Duration.ofSeconds(20)).GET().build();
        int status = httpClient.send(request, HttpResponse.BodyHandlers.discarding()).statusCode();
        return status == 404 || status == 410;
    }

    public record Candidates(Set<String> serialTags, Set<String> ebookTags, Set<String> genres) {
        public Candidates(Set<String> serialTags, Set<String> ebookTags) {
            this(serialTags, ebookTags, Set.of());
        }

        public Optional<String> selected() {
            Set<String> preferred = serialTags.isEmpty() ? ebookTags : serialTags;
            return preferred.size() == 1 ? preferred.stream().findFirst() : Optional.empty();
        }
    }

    Set<String> naverDetailGenres(String tag) throws IOException, InterruptedException {
        if (!tag.startsWith("webnovel:naver-series:") || !WebnovelLinks.isPlatformTag(tag)) return Set.of();
        String id = tag.substring("webnovel:naver-series:".length());
        HttpRequest request = HttpRequest.newBuilder(URI.create("https://series.naver.com/novel/detail.series?productNo=" + id))
                .header("User-Agent", "Mozilla/5.0")
                .timeout(Duration.ofSeconds(20)).GET().build();
        HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() != 200) throw new IOException("Naver genre lookup returned HTTP " + response.statusCode());
        Set<String> genres = new HashSet<>();
        Jsoup.parse(response.body()).select("li.info_lst a[href*=genreCode]")
                .forEach(label -> WebnovelGenres.addPlatformLabel(genres, label.text()));
        return genres;
    }

    public Candidates search(Platform platform, String title, List<String> authors) throws IOException, InterruptedException {
        if (title == null || title.isBlank() || authors == null || authors.stream().noneMatch(a -> a != null && !a.isBlank())) {
            return new Candidates(Set.of(), Set.of());
        }
        String keyword = URLEncoder.encode(baseTitle(workTitle(title)), StandardCharsets.UTF_8);
        String url = switch (platform) {
            case NAVER_SERIES -> "https://series.naver.com/search/search.series?t=novel&q=" + keyword + "&page=1";
            case KAKAO -> "https://bff-page.kakao.com/api/gateway/api/v2/search/series?category_uid=11&is_complete=false&sort_type=ACCURACY&size=10&page=0&keyword=" + keyword;
            case MUNPIA -> "https://www.munpia.com/api/v1/main/search?tab=NOVEL&sort=SIMILARITY&novelType=ALL&finishedOnly=false&adultMode=false&size=10&page=0&query=" + keyword;
            case NOVELPIA -> "https://novelpia.com/proc/novel?cmd=novel_search&rows=25&search_type=novel_name&sort_col=count_good&page=1&search_val=" + keyword;
        };
        HttpRequest request = HttpRequest.newBuilder(URI.create(url))
                .header("User-Agent", "Mozilla/5.0")
                .header("Accept", "application/json, text/html")
                .header("Referer", switch (platform) {
                    case KAKAO -> "https://page.kakao.com/";
                    case MUNPIA -> "https://www.munpia.com/";
                    case NOVELPIA -> "https://novelpia.com/";
                    case NAVER_SERIES -> "https://series.naver.com/";
                })
                .timeout(Duration.ofSeconds(20)).GET().build();
        HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() != 200) throw new IOException(platform + " search returned HTTP " + response.statusCode());
        String body = response.body();
        return switch (platform) {
            case NAVER_SERIES -> naverCandidates(body, title, authors);
            case KAKAO -> kakaoCandidates(body, title, authors);
            case MUNPIA -> munpiaCandidates(body, title, authors);
            case NOVELPIA -> novelpiaCandidates(body, title, authors);
        };
    }

    Candidates naverCandidates(String html, String title, List<String> authors) throws IOException {
        Document document = Jsoup.parse(html);
        if (document.selectFirst("ul.lst_list") == null && !document.text().contains("검색결과가 없습니다")) {
            throw new IOException("Unexpected Naver search response");
        }
        Set<String> serial = new HashSet<>();
        Set<String> ebooks = new HashSet<>();
        for (Element item : document.select("ul.lst_list > li").stream().limit(10).toList()) {
            Element image = item.selectFirst("a.pic img[alt]");
            Element link = item.selectFirst("h3 a[href*=productNo=]");
            Element author = item.selectFirst(".author");
            if (image == null || link == null || author == null) continue;
            String candidateTitle = image.attr("alt");
            String id = link.attr("href").replaceFirst(".*[?&]productNo=([0-9]+).*", "$1");
            if (matches(title, authors, candidateTitle, author.text()) && id.matches("[0-9]+")) {
                (isVolumeTitle(candidateTitle) ? ebooks : serial).add("webnovel:naver-series:" + id);
            }
        }
        return new Candidates(serial, ebooks);
    }

    Candidates kakaoCandidates(String json, String title, List<String> authors) throws IOException {
        JsonNode list = objectMapper.readTree(json).path("result").path("list");
        requireArray(list);
        Set<String> serial = new HashSet<>();
        Set<String> ebooks = new HashSet<>();
        Set<String> genres = new HashSet<>();
        int examined = 0;
        for (JsonNode item : list) {
            if (examined++ == 10) break;
            String candidateTitle = item.path("title").asText("");
            if (item.path("category_uid").asInt() == 11
                    && matches(title, authors, candidateTitle, item.path("authors").asText(""))) {
                boolean ebook = item.path("operator_property").path("is_book").asBoolean(false) || isVolumeTitle(candidateTitle);
                if (addId(ebook ? ebooks : serial, "kakao", item.path("series_id"))) {
                    addLabels(genres, item.path("sub_category"));
                    addLabels(genres, item.path("tags"));
                }
            }
        }
        return new Candidates(serial, ebooks, genres);
    }

    Candidates munpiaCandidates(String json, String title, List<String> authors) throws IOException {
        JsonNode list = objectMapper.readTree(json).path("result").path("searchNovelTabDtos");
        requireArray(list);
        Set<String> serial = new HashSet<>();
        Set<String> ebooks = new HashSet<>();
        Set<String> genres = new HashSet<>();
        int examined = 0;
        for (JsonNode item : list) {
            if (examined++ == 10) break;
            String candidateTitle = item.path("title").asText("");
            if (matches(title, authors, candidateTitle, item.path("author").asText(""))) {
                boolean ebook = item.path("ebook").asBoolean(false) || isVolumeTitle(candidateTitle);
                if (addId(ebook ? ebooks : serial, "munpia", item.path("novelId"))) {
                    addLabels(genres, item.path("mainGenre"));
                    addLabels(genres, item.path("subGenre"));
                    addLabels(genres, item.path("tag"));
                }
            }
        }
        return new Candidates(serial, ebooks, genres);
    }

    Candidates novelpiaCandidates(String json, String title, List<String> authors) throws IOException {
        JsonNode root = objectMapper.readTree(json);
        if (root.path("status").asInt() != 200) throw new IOException("Novelpia search failed");
        JsonNode list = root.path("list");
        requireArray(list);
        Set<String> serial = new HashSet<>();
        Set<String> ebooks = new HashSet<>();
        Set<String> genres = new HashSet<>();
        int examined = 0;
        for (JsonNode item : list) {
            if (examined++ == 25) break;
            String candidateTitle = item.path("novel_name").asText("");
            if (matches(title, authors, candidateTitle, item.path("writer_nick").asText(""))) {
                if (addId(isVolumeTitle(candidateTitle) ? ebooks : serial, "novelpia", item.path("novel_no"))) {
                    addLabels(genres, item.path("novel_genre_arr"));
                }
            }
        }
        return new Candidates(serial, ebooks, genres);
    }

    Set<String> parseNaver(String html, String title, List<String> authors) throws IOException {
        return naverCandidates(html, title, authors).selected().stream().collect(Collectors.toSet());
    }

    Set<String> parseKakao(String json, String title, List<String> authors) throws IOException {
        return kakaoCandidates(json, title, authors).selected().stream().collect(Collectors.toSet());
    }

    Set<String> parseMunpia(String json, String title, List<String> authors) throws IOException {
        return munpiaCandidates(json, title, authors).selected().stream().collect(Collectors.toSet());
    }

    Set<String> parseNovelpia(String json, String title, List<String> authors) throws IOException {
        return novelpiaCandidates(json, title, authors).selected().stream().collect(Collectors.toSet());
    }

    private void requireArray(JsonNode list) throws IOException {
        if (!list.isArray()) throw new IOException("Unexpected platform search response");
    }

    private boolean addId(Set<String> matches, String platform, JsonNode id) {
        String value = id.asText("");
        if (!value.matches("[0-9]+")) return false;
        matches.add("webnovel:" + platform + ":" + value);
        return true;
    }

    private void addLabels(Set<String> genres, JsonNode labels) {
        if (labels.isArray()) {
            for (JsonNode label : labels) {
                WebnovelGenres.addPlatformLabel(genres, label.asText(null));
            }
        } else {
            WebnovelGenres.addPlatformLabel(genres, labels.asText(null));
        }
    }

    private boolean matches(String title, List<String> authors, String candidateTitle, String candidateAuthors) {
        if (!normalize(baseTitle(workTitle(title))).equals(normalize(baseTitle(workTitle(candidateTitle))))) return false;
        Set<String> expectedAuthors = authors.stream().filter(a -> a != null && !a.isBlank())
                .map(this::normalize).collect(Collectors.toSet());
        for (String author : candidateAuthors.split("[,·/]")) {
            String candidate = normalize(author);
            for (String expected : expectedAuthors) {
                if (expected.equals(candidate)) return true;
                String expectedBase = stripHanjaSuffix(expected);
                String candidateBase = stripHanjaSuffix(candidate);
                if (expectedBase.equals(candidateBase)
                        && (expectedBase.equals(expected) || candidateBase.equals(candidate))) return true;
            }
        }
        return false;
    }

    private String stripHanjaSuffix(String name) {
        return name.replaceFirst("\\([\\p{IsHan}]+\\)$", "");
    }

    private boolean isVolumeTitle(String title) {
        return !baseTitle(title).equals(title.trim());
    }

    private String baseTitle(String title) {
        return title.trim().replaceFirst("(?i)\\s*\\[(단행본|d)\\]\\s*$", "").trim();
    }

    static String workTitle(String title) {
        if (title == null) return null;
        String workTitle = TITLE_ANNOTATIONS.matcher(title).replaceFirst("").strip();
        return workTitle.isEmpty() ? title : workTitle;
    }

    private String normalize(String value) {
        return Normalizer.normalize(value, Normalizer.Form.NFKC).replaceAll("\\s+", "").toLowerCase(Locale.ROOT);
    }
}
