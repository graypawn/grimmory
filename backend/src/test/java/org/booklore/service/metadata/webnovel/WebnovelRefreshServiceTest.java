package org.booklore.service.metadata.webnovel;

import org.junit.jupiter.api.Test;
import org.jsoup.Jsoup;
import org.booklore.mapper.BookMetadataMapper;
import org.booklore.model.MetadataUpdateContext;
import org.booklore.model.dto.Book;
import org.booklore.model.dto.BookMetadata;
import org.booklore.model.entity.AuthorEntity;
import org.booklore.model.entity.BookEntity;
import org.booklore.model.entity.BookMetadataEntity;
import org.booklore.model.entity.TagEntity;
import org.booklore.repository.BookMetadataRepository;
import org.booklore.repository.BookRepository;
import org.booklore.service.book.BookService;
import org.booklore.service.metadata.MetadataRefreshService;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.SimpleTransactionStatus;
import org.mockito.ArgumentCaptor;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Optional;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

class WebnovelRefreshServiceTest {
    @Test
    void rendersBothPreferredSerialMatchesAsNumberedLinks() {
        Set<String> tags = new HashSet<>();
        var result = new WebnovelSearch.Candidates(
                Set.of("webnovel:naver-series:200", "webnovel:naver-series:19"),
                Set.of("webnovel:naver-series:30"));
        WebnovelRefreshService.mergePlatformTags(tags, List.of(result));

        String description = WebnovelLinks.withLinks("<p>줄거리</p>", tags);
        var links = Jsoup.parseBodyFragment(description).select(".booklore-webnovel-links a");
        assertThat(links.eachText()).containsExactly("네이버 1", "네이버 2");
        assertThat(links.eachAttr("href")).containsExactly(
                "https://series.naver.com/novel/detail.series?productNo=19",
                "https://series.naver.com/novel/detail.series?productNo=200");
        assertThat(WebnovelLinks.synopsis(description)).isEqualTo("<p>줄거리</p>");
    }

    @Test
    void replacesAConfirmedVolumeWithTheSerial() {
        Set<String> tags = new HashSet<>(Set.of("판타지", "webnovel:munpia:2"));
        var result = new WebnovelSearch.Candidates(Set.of("webnovel:munpia:1"), Set.of("webnovel:munpia:2"));
        WebnovelRefreshService.mergePlatformTags(tags, List.of(result));
        assertThat(tags).containsExactlyInAnyOrder("판타지", "webnovel:munpia:1");
    }

    @Test
    void keepsAnExistingIdWhenItsEditionIsUnknownAndAddsTheNewSerial() {
        Set<String> tags = new HashSet<>(Set.of("webnovel:munpia:99"));
        var result = new WebnovelSearch.Candidates(Set.of("webnovel:munpia:1"), Set.of("webnovel:munpia:2"));
        WebnovelRefreshService.mergePlatformTags(tags, List.of(result));
        assertThat(tags).containsExactlyInAnyOrder("webnovel:munpia:99", "webnovel:munpia:1");
    }

    @Test
    void removesAConfirmedVolumeWhenTheSerialIsAlreadyStored() {
        Set<String> tags = new HashSet<>(Set.of("webnovel:munpia:1", "webnovel:munpia:2"));
        var result = new WebnovelSearch.Candidates(Set.of("webnovel:munpia:1"), Set.of("webnovel:munpia:2"));
        WebnovelRefreshService.mergePlatformTags(tags, List.of(result));
        assertThat(tags).containsExactly("webnovel:munpia:1");
    }

    @Test
    void preservesFailedPlatformAndUpdatesSuccessfulPlatform() throws Exception {
        BookService books = mock(BookService.class);
        BookRepository bookRepository = mock(BookRepository.class);
        BookMetadataRepository metadataRepository = mock(BookMetadataRepository.class);
        BookMetadataMapper mapper = mock(BookMetadataMapper.class);
        MetadataRefreshService updater = mock(MetadataRefreshService.class);
        WebnovelSearch search = mock(WebnovelSearch.class);
        PlatformTransactionManager transactionManager = mock(PlatformTransactionManager.class);
        when(transactionManager.getTransaction(any())).thenReturn(new SimpleTransactionStatus());
        var snapshot = BookMetadata.builder().title("작품").authors(List.of("작가"))
                .description(WebnovelLinks.withLinks("<p>줄거리</p>", Set.of("webnovel:munpia:9")))
                .tags(Set.of("판타지", "webnovel:kakao:22")).build();
        var metadata = BookMetadataEntity.builder().bookId(1L).title("작품")
                .authors(new ArrayList<>(List.of(AuthorEntity.builder().name("작가").build())))
                .tags(new HashSet<>(Set.of(TagEntity.builder().name("판타지").build(),
                        TagEntity.builder().name("webnovel:kakao:22").build()))).build();
        var book = BookEntity.builder().id(1L).metadata(metadata).build();
        when(books.getBook(1L, true)).thenReturn(Book.builder().id(1L).metadata(snapshot).build());
        when(mapper.toBookMetadata(metadata, true)).thenReturn(snapshot);
        when(metadataRepository.lockByBookId(1L)).thenReturn(Optional.of(metadata));
        when(bookRepository.findAllWithMetadataByIds(Set.of(1L))).thenReturn(List.of(book));
        when(search.search(any(), anyString(), anyList())).thenReturn(new WebnovelSearch.Candidates(Set.of(), Set.of()));
        when(search.search(eq(WebnovelSearch.Platform.KAKAO), anyString(), anyList())).thenThrow(new IOException("down"));
        when(search.search(eq(WebnovelSearch.Platform.MUNPIA), anyString(), anyList()))
                .thenReturn(new WebnovelSearch.Candidates(Set.of("webnovel:munpia:10"), Set.of()));
        when(search.isUnavailable("webnovel:munpia:9")).thenReturn(true);

        var service = new WebnovelRefreshService(books, bookRepository, metadataRepository, mapper, updater, search, transactionManager);
        var result = service.refresh(1L);

        var context = ArgumentCaptor.forClass(MetadataUpdateContext.class);
        verify(updater).updateBookMetadata(context.capture());
        var update = context.getValue().getMetadataUpdateWrapper().getMetadata();
        assertThat(WebnovelLinks.fromDescription(update.getDescription()))
                .containsExactlyInAnyOrder("webnovel:kakao:22", "webnovel:munpia:10");
        assertThat(WebnovelLinks.synopsis(update.getDescription())).isEqualTo("<p>줄거리</p>");
        assertThat(update.getTags()).isNullOrEmpty();
        assertThat(result.failedPlatforms()).containsExactly("KAKAO");
        verify(search, never()).isUnavailable("webnovel:kakao:22");
    }
}
