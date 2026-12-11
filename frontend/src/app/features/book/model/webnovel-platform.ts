export interface WebnovelPlatformLink {
  label: string;
  url: string;
}

export function parseWebnovelPlatformTag(tag: string): WebnovelPlatformLink | null {
  const match = /^webnovel:(naver-series|kakao|munpia|novelpia):(\d+)$/.exec(tag);
  if (!match) return null;

  const platforms: Record<string, {label: string; url: string}> = {
    'naver-series': {label: '네이버', url: 'https://series.naver.com/novel/detail.series?productNo='},
    kakao: {label: '카카오', url: 'https://page.kakao.com/content/'},
    munpia: {label: '문피아', url: 'https://novel.munpia.com/'},
    novelpia: {label: '노벨피아', url: 'https://novelpia.com/novel/'},
  };
  const platform = platforms[match[1]];
  return {label: platform.label, url: platform.url + match[2]};
}
