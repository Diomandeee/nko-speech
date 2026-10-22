---
status: current
describes: [tone/ocr/ocr.py]
owner_lane: nko-speech-ondevice-rebuild
---

# Fonts for synthetic OCR lines

`ocr.py render --fonts <dir>` uses every `.ttf`/`.otf` in the directory, and renders a line in a font only if that
font covers all of the line's characters. The font files are not in the repo. On Mac4 they live in
`~/Developer/nko-speech-work/fonts-v2/`.

| File | N'Ko coverage (of 62) | Source | License | sha256 |
|---|---|---|---|---|
| NotoSansNKo-Regular.ttf | 62 | macOS Supplemental fonts (Google Noto) | OFL 1.1 | 72107ca6885331147fb0ca4d7a71f96e6b3e989a75d66ef979a96966b28f8526 |
| NotoSansNKoUnjoined.ttf (variable; weights 400, 550, 700) | 62 | google/fonts ofl/notosansnkounjoined | OFL 1.1 | 9da7c2cd66449822e9b6014a9d59470c9a20fc4c4b831aebc72d308b93ebc4d4 |
| Conakry.ttf | 59, no U+07FD..U+07FF | evertype.com/fonts/nko/ConakryFont.zip (Michael Everson) | OFL 1.1 | 117bd06139e6c3c098ff345e496c406ef8b73a1d227d51fb25d10ac18479d5d5 |
| DejaVuSans.ttf | 54, no ߨ ߩ ߪ | github.com/dejavu-fonts/dejavu-fonts release 2.37 | Bitstream Vera license + public domain changes | 7da195a74c55bef988d0d48f9508bd5d849425c1770dba5d7bfc6ce9ed848954 |
| DejaVuSans-Bold.ttf | 54 | same | same | e6476c1b80502924294eed40894c5b18e06c181444ca953e5334262df9c27724 |
| DejaVuSansCondensed.ttf | 54 | same | same | 8550cd5ca1acb65a8fc7877c46939cd0b4d909f8e7bc1e24716873d918c5e549 |
| unifont.otf (bitmap style) | 62 | unifoundry.com unifont-16.0.04 font-builds | GPL 2+ with font embedding exception, or OFL 1.1 | 0e3981ab552231b5a2a870f2b61741903a4bf25c23ef5aeb05fdced1b3c7af4d |

The 62 code points are the non-control characters in U+07C0..U+07FF. DejaVu also lacks U+07F6, U+07F7 and
U+07FD..U+07FF.

**Deliberately not used: Afronik N'Ko.** koussedia/nko-ocr-dataset renders its lines in Noto Sans NKo and Afronik.
Keeping Afronik out of training keeps koussedia an unseen-font test.

The first OCR model (`nko-ocr-crnn-20261022`) used only the Noto and Conakry rows. The second (`ocr_v2`) uses every
row, plus faux bold, horizontal stretch, shear and slight rotation (`warp` in ocr.py), so that the position of a mark
relative to its letter varies.
