import {describe, expect, it} from 'vitest';
import {parseWebnovelPlatformTag} from './webnovel-platform';

describe('parseWebnovelPlatformTag', () => {
  it('maps known platform IDs to official work links', () => {
    expect(parseWebnovelPlatformTag('webnovel:munpia:104753')).toEqual({
      label: '문피아', url: 'https://novel.munpia.com/104753'
    });
    expect(parseWebnovelPlatformTag('webnovel:naver-series:3400123')?.label).toBe('네이버');
    expect(parseWebnovelPlatformTag('webnovel:kakao:29226849')?.label).toBe('카카오');
    expect(parseWebnovelPlatformTag('webnovel:novelpia:433986')?.label).toBe('노벨피아');
  });

  it('does not turn unknown or malformed tags into links', () => {
    expect(parseWebnovelPlatformTag('webnovel:munpia:123/other')).toBeNull();
    expect(parseWebnovelPlatformTag('webnovel:other:123')).toBeNull();
    expect(parseWebnovelPlatformTag('판타지')).toBeNull();
  });
});
