# cocktail-asr

Chuyển giọng nói thành văn bản cho hội thoại nhiều người nói chồng lên nhau (cocktail party problem), tập trung vào tiếng Việt.

```
audio ─► diarization (VAD + OSD + ai nói lúc nào) ─► vùng nói chồng ─► tách nguồn (chỉ vùng đó) ─► ASR từng người ─► transcript
```

| Lệnh | Việc làm | Chạy ở đâu |
|---|---|---|
| `cocktail prepare-manifest` | Lập chỉ mục corpus một người nói (VIVOS, thư mục, TSV) thành `manifest.jsonl` | Máy cá nhân / Kaggle CPU |
| `cocktail simulate` | Sinh **ViMix**: hội thoại 2–3 người có nói chồng, vang phòng, nhiễu, nhãn chính xác | Máy cá nhân / Kaggle CPU |
| `cocktail export-pyannote` | Tạo `database.yml` cho pyannote | Bất kỳ |
| `cocktail train-seg` | Fine-tune `pyannote/segmentation-3.0` (VAD + OSD + local diarization) | Kaggle GPU |
| `cocktail run` | Chạy toàn bộ pipeline, xuất transcript `.txt`, `.srt`, RTTM, SegLST | Kaggle GPU |
| `cocktail eval` | DER, DER@overlap, cpWER, ORC-WER, SI-SDRi, chia theo mức overlap | CPU |
| `cocktail compare` | Gộp nhiều lần chạy thành bảng ablation | Bất kỳ |
| `cocktail demo` | Giao diện web Gradio: tải lên / ghi âm → transcript có màu theo người nói + dòng thời gian | Kaggle GPU (`--fake`: CPU) |

---

## 1. Cài đặt

```bash
git clone https://github.com/<ban>/cocktail-asr.git
cd cocktail-asr
pip install -e .            # tạo lệnh `cocktail`
pip install -e ".[track]"   # tùy chọn: wandb + rich
```

Yêu cầu Python ≥ 3.10 (pyannote.audio 4.x).

**Windows:** bấm đúp `CAI_DAT.bat` để tự cài đặt và chạy thử. Trên máy có Smart App Control, file `cocktail.exe` bị chặn, nên thay `cocktail ...` bằng `.\cocktail.cmd ...` trong mọi lệnh của README.

Riêng lệnh `train-seg` với `--init pyannote/segmentation-3.0`: vào trang model trên Hugging Face, bấm đồng ý điều kiện sử dụng, tạo access token, rồi `export HF_TOKEN=hf_...`. Trên Kaggle, lưu token vào **Add-ons → Secrets** với tên `HF_TOKEN`.

## 2. Quy trình đầy đủ

### Bước 1: manifest

```bash
# VIVOS (bản zip gốc: vivos/train/prompts.txt, vivos/train/waves/<SPK>/*.wav)
cocktail prepare-manifest --format vivos --source /data/vivos --out data/manifests/vivos.jsonl

# Corpus bất kỳ theo dạng <root>/<speaker>/*.wav (+ file .txt cùng tên nếu có transcript)
cocktail prepare-manifest --format folder --source /data/my_corpus --out data/manifests/mine.jsonl

# Hoặc file TSV: audio<TAB>speaker<TAB>text
cocktail prepare-manifest --format tsv --source /data/list.tsv --out data/manifests/list.jsonl
```

### Bước 2: sinh ViMix

```bash
cocktail simulate \
  --manifest data/manifests/vivos.jsonl data/manifests/mine.jsonl \
  --out data/vimix_v1 \
  --counts train:2000,dev:200,test:200 \
  --duration 30:90 --speakers 2,3 \
  --overlap-prob 0.1:0.5 \
  --noise-dir /data/musan/noise \
  --save-sources --workers 4
```

Cuối lệnh sẽ in thống kê (số giờ, tỉ lệ overlap trung bình và p10–p90 của từng split).

Các tham số quan trọng:

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--counts` | Số hội thoại mỗi split | `train:2000,dev:200,test:200` |
| `--speaker-split` | Tỉ lệ chia **người nói** train/dev/test. Các tập không trùng người, nên test toàn giọng mới | `0.8,0.1,0.1` |
| `--overlap-prob a:b` | Xác suất một lượt lời chen vào lượt trước. Mỗi hội thoại bốc một giá trị trong [a, b], nên tập dữ liệu trải đều nhiều mức overlap | `0.1:0.5` (tỉ lệ overlap ~10%, gần hội thoại thật) |
| `--overlap` | Độ dài đoạn nói chồng (giây) | `0.3:3.0` |
| `--max-concurrent` | Số người tối đa nói cùng lúc | `2` |
| `--rir-prob`, `--rt60` | Xác suất thêm vang phòng (pyroomacoustics) và RT60 | `0.7`, `0.2:0.7` |
| `--noise-dir`, `--snr` | Thư mục nhiễu (vd. MUSAN). Nếu không có thì dùng pink noise | SNR `5:25` dB |
| `--babble-prob` | Thêm tiếng người nói nền **không gán nhãn** (quán cà phê thật sự) | `0` |
| `--save-sources` | Lưu track riêng từng người, dùng để đo SI-SDR cho separation | tắt |
| `--seed` | Cùng seed thì cùng dữ liệu, không phụ thuộc số worker | `1234` |

Muốn có tập test khó hơn để phân tích: chạy thêm một lần với `--counts test:200 --overlap-prob 0.5:0.8 --out data/vimix_hard`.

Cấu trúc đầu ra:

```
data/vimix_v1/
├── wav/{uri}.wav            # hỗn hợp 16 kHz mono
├── rttm/{uri}.rttm          # ai nói lúc nào (nhãn VAD/OSD/diarization)
├── seglst/{uri}.json        # ai nói gì: đầu vào cho meeteval (cpWER)
├── sources/{uri}/{spk}.wav  # (nếu --save-sources) track từng người
├── meta/{split}.jsonl       # thời lượng, số người, overlap_ratio, SNR, có vang không
├── speakers.json            # danh sách người nói của từng split
└── config.json              # tham số đã dùng, để tái lập
```

Ghi chú về nhãn: ranh giới tiếng nói trong từng câu được lấy bằng VAD năng lượng trên audio sạch, **trước** khi thêm vang và nhiễu. Khoảng lặng ngắn hơn 0,3 giây giữa các từ vẫn tính là đang nói.

Ước lượng dung lượng: 2.400 hội thoại × ~60 giây ≈ 40 giờ ≈ 4,6 GB WAV, cộng thêm khoảng gấp đôi nếu bật `--save-sources`.

### Bước 3: xuất protocol pyannote

```bash
cocktail export-pyannote --data data/vimix_v1
# -> data/vimix_v1/pyannote/database.yml, protocol ViMix.SpeakerDiarization.default
```

Đường dẫn trong `database.yml` là tương đối, nên có thể nén cả thư mục `vimix_v1` rồi tải lên làm **Kaggle Dataset** mà không phải sửa gì.

### Bước 4: fine-tune segmentation

```bash
cocktail train-seg \
  --database data/vimix_v1/pyannote/database.yml \
  --init pyannote/segmentation-3.0 \
  --out runs/seg_v1 --epochs 20 --batch-size 64 --lr 1e-4
```

- Checkpoint lưu ở `runs/seg_v1/checkpoints/` (`best-*.ckpt` theo DER trên dev, và `last.ckpt`).
- Log CSV ở `runs/seg_v1/logs/`. Thêm `--wandb <project>` để theo dõi online.
- Hết giờ phiên Kaggle thì chạy lại với `--resume runs/seg_v1/checkpoints/last.ckpt`.
- `--freeze-sincnet` giữ nguyên lớp SincNet đầu vào, hữu ích khi ít dữ liệu.
- `--init scratch` train từ đầu, dùng làm dòng so sánh trong bảng ablation.

### Bước 5: chạy pipeline

```bash
# File bất kỳ (sản phẩm thật)
cocktail run --audio cuoc_hop.wav --out runs/demo

# Tập test ViMix, dùng segmentation đã fine-tune
cocktail run --data data/vimix_v1 --split test \
  --segmentation runs/seg_v1/checkpoints/best-epoch=07.ckpt \
  --separation overlap --save-sep --out runs/D_finetuned_ovsep
```

Kết quả nằm trong `runs/<tên>/txt/` (dạng `[00:12.30 - 00:15.00] SPEAKER_01: ...`), `srt/`, `rttm/`, `seglst/`, và `run.json` (thời gian từng khâu, RTF).

| Tham số | Lựa chọn | Mặc định |
|---|---|---|
| `--diarizer` | `pyannote` (pretrained, có thể thay segmentation bằng `--segmentation <ckpt>`), `oracle` (dùng nhãn thật của ViMix, để tách riêng lỗi của separation + ASR) | `pyannote` |
| `--pipeline` | Tên pipeline pyannote trên HF | `pyannote/speaker-diarization-community-1` |
| `--separation` | `none` / `overlap` (chỉ tách vùng nói chồng) / `all` (tách mọi lượt lời) | `overlap` |
| `--separator`, `--sep-model` | `sepformer` (SpeechBrain), `identity` (không tách, để test) | `speechbrain/sepformer-whamr16k` |
| `--asr`, `--asr-model` | `transformers` (PhoWhisper), `faster-whisper`, `dummy` | `vinai/PhoWhisper-large` |
| `--num-speakers` / `--oracle-num-speakers` | Cho trước số người nói | tự đoán |
| `--context` | Số giây ngữ cảnh lấy thêm hai bên vùng cần tách | `1.0` |

Cách ghép stream sau khi tách: mô hình tách nguồn trả về 2 stream nhưng không biết stream nào của ai. Pipeline lấy thêm `--context` giây ở hai bên vùng chồng lấn; ở những đoạn này thường chỉ một người nói (biết nhờ diarization). Stream nào có năng lượng khớp với đoạn chỉ-có-A thì gán cho A. Độ tin cậy của phép gán được ghi trong `sep/<uri>/sep.json`.

### Bước 6: đánh giá và bảng ablation

```bash
cocktail eval --data data/vimix_v1 --split test --hyp runs/D_finetuned_ovsep
cocktail compare runs/*/eval.json
```

`eval` ghi `eval.md` và `eval.json` vào thư mục run. Các chỉ số được tính trên toàn tập, đồng thời chia theo mức overlap thật của hội thoại (0–5%, 5–15%, 15–30%, >30%):

| Chỉ số | Ý nghĩa |
|---|---|
| DER | Lỗi diarization (collar 0,25 s, có tính vùng chồng lấn) |
| DER@overlap | DER chỉ tính trên vùng có ≥ 2 người nói |
| cpWER | WER có xét đúng người nói: chỉ số chính cho "ai nói gì" |
| ORC-WER | WER bỏ qua người nói: chỉ đo "nói gì" |
| SI-SDRi | Độ cải thiện chất lượng tách nguồn (dB). Cần `--save-sources` lúc simulate và `--save-sep` lúc run |

Chạy cả bộ ablation một lần trên Kaggle:

```bash
!LIMIT=50 bash scripts/kaggle_ablation.sh /kaggle/input/vimix-v1 /kaggle/input/seg-runs/runs/seg/checkpoints/best-epoch=07.ckpt
```

Script chạy 6 cấu hình (A: baseline, B: +tách vùng overlap, C: +fine-tune segmentation, D: cả hai, E: tách mọi nơi, O: oracle diarization) rồi in bảng so sánh. Cấu hình nào đã có `eval.json` thì được bỏ qua, nên nếu phiên Kaggle bị ngắt giữa chừng, chạy lại là tiếp tục.

### Bước 7: demo web (Gradio)

```bash
# Thử giao diện trên laptop: mô hình giả, không tải gì, chạy CPU
cocktail demo --fake                      # Windows: .\cocktail.cmd demo --fake  → mở http://127.0.0.1:7860

# Bản thật (Kaggle, GPU): link công khai *.gradio.live
cocktail demo --segmentation runs/seg/checkpoints/best-epoch=18.ckpt [--asr-model runs/asr_lora/merged] --share
```

Giao diện: tải file (wav/mp3/m4a) hoặc ghi âm; chọn số người nói (tự động hoặc 1–6), bật/tắt tách giọng ở vùng
nói chồng, chọn segmentation pretrained hay fine-tune. Kết quả: transcript `[mm:ss - mm:ss] Người 1: ...` tô màu
theo người nói, dòng thời gian (vùng đỏ = nói chồng), tải về `.txt` / `.srt`, nghe thử giọng đã tách ở 3 vùng
chồng đầu tiên. Tab **So sánh** chạy cùng một file qua cả hai mô hình phân đoạn, đặt hai transcript cạnh nhau.
Mô hình được nạp một lần lúc khởi động; mỗi yêu cầu ghi kết quả vào một thư mục tạm riêng.
Trên Kaggle dùng `notebooks/cp7_demo.ipynb`.

### Bước 8: dịch vụ nội bộ (REST API + giao diện web + Docker)

```bash
# chạy trực tiếp (GPU): giao diện web ở http://localhost:8000/ , tài liệu API ở /docs
export COCKTAIL_API_KEY=doi-khoa-nay
cocktail serve --segmentation best.ckpt --guard full --llm Qwen/Qwen2.5-7B-Instruct

# thử trên laptop, không GPU, không tải mô hình
cocktail serve --fake --llm dummy

# Docker (máy chủ có GPU NVIDIA): đặt checkpoint vào ./models/seg.ckpt, rồi
HF_TOKEN=... COCKTAIL_API_KEY=... docker compose up -d
# thử image không cần GPU/mô hình:
docker run -p 8000:8000 -e COCKTAIL_API_KEY=demo cocktail-asr cocktail serve --fake --llm dummy --host 0.0.0.0
```

Gọi API: `curl -H "X-API-Key: $COCKTAIL_API_KEY" -F file=@hop.m4a -F summarize=true http://localhost:8000/v1/jobs`.
Âm thanh bị xoá ngay sau khi xử lý, kết quả tự xoá sau `--retention-hours` (mặc định 24 giờ).
GitHub Actions (`.github/workflows/docker.yml`) build image và chạy `scripts/docker_smoke.py` mỗi lần đổi mã.

## 3. Chạy trên Kaggle

1. Ở máy cá nhân (hoặc Kaggle CPU): chạy Bước 1–3, nén `data/vimix_v1`, tải lên thành Dataset `vimix-v1`.
2. Tạo notebook mới: bật GPU, Internet ON, thêm Secret `HF_TOKEN`, gắn Dataset `vimix-v1`.
3. Các cell:

```bash
!git clone https://github.com/<ban>/cocktail-asr.git
%cd cocktail-asr
!pip install -q -e .
!bash scripts/kaggle_train_seg.sh /kaggle/input/vimix-v1
```

Script tự đọc `HF_TOKEN` từ Secrets. Nếu thấy `last.ckpt` thì tự resume, nhưng `/kaggle/working` của phiên cũ không tồn tại trong phiên mới. Vì vậy: khi kết thúc phiên, lưu Output thành Dataset `seg-runs`, phiên sau gắn vào và copy về:

```bash
!mkdir -p /kaggle/working/runs && cp -r /kaggle/input/seg-runs/runs/seg /kaggle/working/runs/
```

Mẹo: dùng **Save Version → Save & Run All** để notebook chạy nền mà không cần mở trình duyệt.

## 4. Chạy thử không cần dữ liệu thật

```bash
python tests/make_dummy_corpus.py /tmp/dummy --speakers 30 --utts 6
cocktail prepare-manifest --format folder --source /tmp/dummy --out /tmp/vm/manifest.jsonl
cocktail simulate --manifest /tmp/vm/manifest.jsonl --out /tmp/vm/data --counts train:16,dev:4,test:4 --duration 20:40
cocktail export-pyannote --data /tmp/vm/data
cocktail train-seg --database /tmp/vm/data/pyannote/database.yml --init scratch --out /tmp/vm/run --epochs 1 --batch-size 8 --num-workers 0
cocktail run --data /tmp/vm/data --split test --diarizer oracle --separator identity --asr dummy --out /tmp/vm/runs/smoke
cocktail eval --data /tmp/vm/data --split test --hyp /tmp/vm/runs/smoke
```

Toàn bộ chuỗi này chạy trên CPU trong khoảng nửa phút. Dữ liệu là âm tone giả, nên chỉ dùng để kiểm tra code chạy đúng chứ không phản ánh chất lượng mô hình.

## 5. Cấu trúc mã

```
src/cocktail/
├── cli.py                    # lệnh `cocktail`
├── data/
│   ├── audio.py              # đọc/ghi, resample, energy VAD, pink noise
│   ├── manifest.py           # prepare-manifest
│   ├── simulate.py           # ViMix
│   └── export_pyannote.py    # database.yml
├── train/
│   └── segmentation.py       # fine-tune pyannote segmentation
├── pipeline/
│   ├── diarize.py            # pyannote / oracle, vùng overlap, chia lượt lời
│   ├── separate.py           # SepFormer + gán stream theo ngữ cảnh
│   ├── asr.py                # PhoWhisper (transformers) / faster-whisper
│   └── run.py                # cocktail run
└── eval/
    └── evaluate.py           # cocktail eval / compare
```
