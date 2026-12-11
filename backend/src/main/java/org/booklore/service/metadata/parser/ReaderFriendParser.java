package org.booklore.service.metadata.parser;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.booklore.model.dto.Book;
import org.booklore.model.dto.BookMetadata;
import org.booklore.model.dto.request.FetchMetadataRequest;
import org.booklore.model.enums.MetadataProvider;
import org.booklore.service.appsettings.AppSettingService;
import org.jsoup.Jsoup;
import org.jsoup.nodes.Document;
import org.jsoup.nodes.Element;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.util.*;

@Slf4j
@Service
@RequiredArgsConstructor
public class ReaderFriendParser implements BookParser {
    private static final String BASE_URL = "https://readerfriend.kr";
    private static final Set<String> GENRES = Set.of("현대판타지", "판타지", "로맨스", "무협", "로맨스판타지", "스포츠", "대체역사", "BL");
    private final AppSettingService appSettingService;

    @Override
    public boolean isEnabled() {
        var settings = appSettingService.getAppSettings();
        return settings != null && settings.getMetadataProviderSettings() != null
                && settings.getMetadataProviderSettings().getReaderFriend() != null
                && settings.getMetadataProviderSettings().getReaderFriend().isEnabled();
    }

    @Override
    public List<BookMetadata> fetchMetadata(Book book, FetchMetadataRequest request) {
        var existing = book == null ? null : book.getMetadata();
        String title = request != null && request.getTitle() != null ? request.getTitle()
                : existing == null ? null : existing.getTitle();
        List<String> authors = request != null && request.getAuthor() != null
                ? Arrays.stream(request.getAuthor().split(",")).map(String::trim).filter(s -> !s.isBlank()).toList()
                : existing == null || existing.getAuthors() == null ? List.of() : existing.getAuthors();
        if (title == null || title.isBlank()) return List.of();
        try {
            Document search = Jsoup.connect(BASE_URL + "/novels").data("q", title)
                    .userAgent("Grimmory metadata provider").timeout(15000).get();
            Set<String> paths = new LinkedHashSet<>();
            for (Element link : search.select("ul.cg a[href]")) {
                Element name = link.selectFirst("b");
                Element author = link.selectFirst(".by > span");
                String path = link.attr("href");
                if (path.matches("/novels/\\d+") && name != null && same(title, name.text())
                        && matchesAuthor(authors, author == null ? "" : author.text())) paths.add(path);
            }
            List<BookMetadata> results = new ArrayList<>();
            for (String path : paths.stream().limit(5).toList()) {
                try {
                    BookMetadata metadata = parseDetail(Jsoup.connect(BASE_URL + path)
                            .userAgent("Grimmory metadata provider").timeout(15000).get());
                    if (metadata != null && same(title, metadata.getTitle())
                            && matchesAuthor(authors, metadata.getAuthors().getFirst())) results.add(metadata);
                } catch (IOException e) {
                    log.warn("ReaderFriend detail request failed for {}", path, e);
                }
            }
            return results;
        } catch (IOException e) {
            log.warn("ReaderFriend search failed", e);
            return List.of();
        }
    }

    static BookMetadata parseDetail(Document document) {
        Element title = document.selectFirst("main h1");
        Element author = document.selectFirst(".wby > span");
        Element genre = document.selectFirst(".wby > a[href^=/novels?genre=]");
        if (title == null || author == null || genre == null || !GENRES.contains(genre.text().trim())) return null;
        return BookMetadata.builder().provider(MetadataProvider.ReaderFriend)
                .title(title.text()).authors(List.of(author.text()))
                .categories(Set.of(genre.text().trim())).build();
    }

    private static boolean same(String left, String right) {
        return left.replaceAll("\\s+", "").equalsIgnoreCase(right.replaceAll("\\s+", ""));
    }

    private static boolean matchesAuthor(List<String> authors, String candidate) {
        return authors.isEmpty() || authors.stream().anyMatch(author -> same(author, candidate));
    }

    @Override
    public BookMetadata fetchTopMetadata(Book book, FetchMetadataRequest request) {
        List<BookMetadata> results = fetchMetadata(book, request);
        // A title shared by multiple authors needs an explicit selection.
        return results.size() == 1 ? results.getFirst() : null;
    }
}
