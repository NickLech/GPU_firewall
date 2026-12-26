# Data

Run from the project root:

```bash
mkdir -p data
curl -r 0-99999999 -o data/mawi.pcap.gz \
  http://mawi.nezu.wide.ad.jp/mawi/samplepoint-F/2026/202612251400.pcap.gz
python3 scripts/prepare_data.py
```

`curl` downloads only the first 100 MB of the 16 GB file. The script (Python 3.8 or newer) then creates:

- `packets.bin`: about 2 million real packets
- `rules.bin`: 8192 rules derived from other packets of the same file

Source: [MAWI archive](https://mawi.wide.ad.jp/mawi/), 25 December 2026, for research use only.
