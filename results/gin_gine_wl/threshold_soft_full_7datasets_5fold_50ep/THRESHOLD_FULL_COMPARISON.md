# Thresholded Soft-WL Full Comparison

- Datasets: MUTAG, PTC_MR, ENZYMES, IMDB-BINARY, BZR, COX2, DHFR
- Soft WL: dim=128, init=normal, alpha=1.0
- h search: no-mask only, 1-WL h=1..7 x 2-WL h=1..7; mask runs reuse the dataset's no-mask best h.
- GIN and hard best-mask columns search the same completed mask plan as soft matching; GIN has no WL h, hard uses the dataset's soft no-mask best h.

| Dataset | GIN no mask | GIN median mask | GIN best mask | Soft no mask | Soft median mask | Soft best mask | Hard no mask | Hard median mask | Hard best mask |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MUTAG | 0.7654 | 0.7708 | 0.8081 | 0.8080 (h=7,4) | 0.7575 | 0.8242 (h=7,4) | 0.7760 (h=7,4) | 0.7656 | 0.8134 (h=7,4) |
| PTC_MR | 0.5668 | 0.5582 | 0.6080 | 0.5872 (h=1,1) | 0.5539 | 0.6045 (h=1,1) | 0.5492 (h=1,1) | 0.5507 | 0.6076 (h=1,1) |
| ENZYMES | 0.2917 | 0.2583 | 0.2683 | 0.3267 (h=5,6) | 0.2700 | 0.2717 (h=5,6) | 0.2767 (h=5,6) | 0.2667 | 0.2717 (h=5,6) |
| IMDB-BINARY | 0.7360 | nan | nan | 0.7510 (h=5,2) | nan | nan (h=,) | 0.7320 (h=5,2) | nan | nan (h=,) |
| BZR | 0.8148 | 0.7987 | 0.8469 | 0.8272 (h=6,5) | 0.7988 | 0.8418 (h=6,5) | 0.8172 (h=6,5) | 0.8025 | 0.8420 (h=6,5) |
| COX2 | 0.7881 | 0.7816 | 0.7944 | 0.8009 (h=5,4) | 0.7816 | 0.7966 (h=5,4) | 0.7859 (h=5,4) | 0.7816 | 0.7988 (h=5,4) |
| DHFR | 0.6641 | 0.6151 | 0.6733 | 0.6931 (h=3,3) | 0.6171 | 0.6931 (h=3,3) | 0.6825 (h=3,3) | 0.6158 | 0.6852 (h=3,3) |