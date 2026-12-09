# Evaluasi Lanjutan Out-of-Domain SmartBiz AI — Milestone 4

## 1. Tujuan dan ruang lingkup

Evaluasi ini menguji kemampuan batas penerimaan retrieval SmartBiz AI dalam membedakan pertanyaan yang didukung oleh knowledge base (KB) dari pertanyaan di luar cakupannya. Tujuan utamanya adalah memperluas baseline OOD lima kueri yang sebelumnya menghasilkan rejection rate 100%, mengukur trade-off beberapa threshold, serta memeriksa kegagalan per kueri. Pekerjaan hanya menambah benchmark, evaluator, pengujian, hasil, grafik, dan analisis. Model embedding, threshold aplikasi, pipeline RAG, agent, MCP server, UI, dan database tidak diubah.

Evaluator memakai koleksi Chroma yang sudah ada, model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, cosine similarity `1 - cosine distance`, dan Top-K 10. Untuk menghindari perubahan pada basis data, query dijalankan pada salinan sementara koleksi. Seluruh hasil baseline lama tetap berada pada `results/rag_evaluation.*` dan tidak ditimpa.

## 2. Dataset dan ground truth

Dataset baru terdiri dari 56 kueri yang diberi label sebelum dijalankan:

| Kelompok | Jumlah | Expected behavior |
|---|---:|---|
| Completely unrelated OOD | 6 | reject |
| Near-domain OOD | 12 | reject |
| Semantic-overlap OOD | 6 | reject |
| Paraphrased OOD | 6 | reject |
| Mixed-domain (bagian bisnis didukung + bagian di luar KB) | 6 | partial answer |
| Kontrol in-domain (langsung, sinonim, multi-step) | 15 | answer |
| Ambiguous | 5 | clarify |
| **Total** | **56** | |

Ground truth kontrol bisnis mengacu pada sumber PDF yang sama dengan benchmark awal. Kueri near-domain menyentuh topik bisnis yang tidak dijawab oleh dokumen yang tersedia, misalnya pajak tahun berjalan, tarif pinjaman spesifik, BPOM, DJKI, OSS, BPJS, waralaba, dan bea impor. Semantic overlap sengaja memakai istilah yang dekat dengan kosa kata dokumen tetapi berbeda makna/tugas, misalnya saham perusahaan vs persediaan, blockchain vs pencatatan aset tetap, pembangkit listrik vs beban listrik, dan harga tiket konser vs transaksi penjualan barang. Kueri informal/parafrasa menggunakan ragam percakapan dan sinonim.

Ground truth adalah penilaian manual terhadap cakupan dokumen, bukan hasil anotasi multi-penilai atau penilaian relevansi tiap chunk. Kueri campuran dimasukkan ke kelas positif karena ada satu sub-pertanyaan yang dapat dijawab; expected behavior-nya tetap *partial answer*, bukan jawaban untuk keseluruhan kueri. Metrik retrieval tidak dapat memastikan model menghilangkan bagian yang tidak didukung. Lima kueri ambigu meminta klarifikasi dan dikeluarkan dari seluruh confusion matrix dan metrik klasifikasi; auto-accept rate-nya dilaporkan terpisah.

## 3. Metodologi dan definisi metrik

Untuk setiap kueri, evaluator membuat embedding sekali, mengambil 10 chunk terdekat, merekam top-1 cosine similarity, sumber/chunk teratas, sumber dalam Top-K, dan waktu embedding serta pencarian Chroma. Prediksi biner pada threshold `t` adalah *accepted* jika top-1 similarity `>= t`; selain itu *rejected*. Ini sama dengan aturan penerimaan retrieval yang sedang dipakai, tanpa mengubah konfigurasi aplikasinya.

- **Kelas positif:** kueri yang diharapkan memperoleh jawaban berbasis sumber, yaitu kontrol in-domain serta kueri mixed yang mengharapkan jawaban parsial.
- **Kelas negatif:** 30 kueri pure OOD (empat kelompok OOD non-mixed).
- **Confusion matrix:** baris adalah ground truth `[positif, negatif]`, kolom adalah prediksi `[accepted, rejected]`; `TP` = supported diterima, `FN` = supported ditolak, `FP` = OOD diterima, `TN` = OOD ditolak.
- **Accuracy, precision, recall, F1:** dihitung pada 51 kueri positif/negatif; 5 ambiguous dikecualikan.
- **OOD rejection rate:** `TN / 30`; **false acceptance rate (FAR):** `FP / 30`.
- **False rejection rate (FRR):** `FN / 21` (15 kontrol + 6 mixed). FRR khusus kontrol in-domain juga dilaporkan dengan denominator 15, agar dampak mixed terlihat terpisah.
- **Retrieval latency:** waktu embedding + vector search per kueri; tidak mencakup startup, Gemini, jaringan, maupun pemrosesan agent.

Top-K tetap 10 untuk semua threshold. Sensitivity sweep menggunakan threshold 0.35, 0.40, 0.45, 0.48, 0.50, 0.55, 0.60, dan 0.65. Kueri ambiguous tidak dipaksa menjadi kelas positif/negatif; karena itu angka auto-accept mereka bukan bagian dari FAR atau confusion matrix.

## 4. Hasil retrieval-level

### 4.1 Threshold existing 0.50

Eksperimen aktual pada 56 kueri menghasilkan 51 kueri evaluabel dan 5 kueri ambiguous. Pada threshold existing 0.50:

| Metrik | Hasil |
|---|---:|
| Confusion matrix (aktual positif/negatif × prediksi accepted/rejected) | `[[20, 1], [14, 16]]` |
| Accuracy | 0.706 |
| Precision | 0.588 |
| Recall | 0.952 |
| F1-score | 0.727 |
| OOD rejection rate | 0.533 (16/30) |
| False acceptance rate | 0.467 (14/30) |
| False rejection rate, termasuk mixed | 0.048 (1/21) |
| False rejection kontrol in-domain | 0.000 (0/15) |
| Ambiguous auto-accept rate (dilaporkan terpisah) | 0.600 (3/5) |
| Latency embedding + retrieval (mean / median / maksimum) | 39.28 / 33.62 / 348.27 ms per kueri |

Jadi, threshold 0.50 mempertahankan semua kontrol in-domain, tetapi pada benchmark yang lebih beragam menerima 14 dari 30 pertanyaan pure OOD. Hasil 100% rejection pada lima contoh awal tidak mewakili variasi near-domain dan semantic overlap.

### 4.2 Sensitivity analysis

| Threshold | Accuracy | Precision | Recall | F1 | OOD reject | OOD FAR | Supported FRR | Kontrol FRR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 0.529 | 0.467 | 1.000 | 0.636 | 0.200 | 0.800 | 0.000 | 0.000 |
| 0.40 | 0.569 | 0.488 | 0.952 | 0.645 | 0.300 | 0.700 | 0.048 | 0.000 |
| 0.45 | 0.627 | 0.526 | 0.952 | 0.678 | 0.400 | 0.600 | 0.048 | 0.000 |
| 0.48 | 0.667 | 0.556 | 0.952 | 0.702 | 0.467 | 0.533 | 0.048 | 0.000 |
| **0.50** | **0.706** | **0.588** | **0.952** | **0.727** | **0.533** | **0.467** | **0.048** | **0.000** |
| 0.55 | 0.745 | 0.633 | 0.905 | **0.745** | 0.633 | 0.367 | 0.095 | 0.000 |
| 0.60 | **0.765** | 0.680 | 0.810 | 0.739 | 0.733 | 0.267 | 0.190 | 0.067 |
| 0.65 | 0.745 | **0.750** | 0.571 | 0.649 | **0.867** | **0.133** | 0.429 | 0.267 |

Menaikkan threshold memang mengurangi false acceptance, tetapi menaikkan false rejection secara nyata. Pada 0.60 satu kontrol in-domain mulai ditolak (`control-synonym-05`, similarity 0.552); pada 0.65 empat kontrol ditolak (4/15), termasuk pertanyaan pengadaan BUMDes (0.604), pembukuan pemasukan/pengeluaran (0.649), penyimpanan bahan baku (0.552), serta pemeriksaan selisih stok (0.640). Di threshold 0.65, recall turun menjadi 0.571 dan F1 menjadi 0.649 meskipun OOD rejection naik menjadi 0.867.

Threshold 0.55 memberikan F1 tertinggi pada sweep dan tidak menolak kontrol in-domain pada sampel ini, sedangkan 0.60 memberikan accuracy tertinggi. Namun, 0.55 tetap menerima 11/30 OOD dan menolak dua mixed; 0.60 menerima 8/30 OOD, menolak empat supported (termasuk satu kontrol dan tiga mixed). Tidak ada threshold yang menyelesaikan seluruh trade-off. Hasil ini cukup untuk menunjukkan risiko threshold, tetapi belum menjadi dasar perubahan konfigurasi default karena benchmark kecil, berasal dari satu KB, dan belum memiliki holdout independen.

![Confusion matrix pada threshold 0.50](../results/ood_advanced_confusion_matrix.png)

![Sensitivity threshold dan metrik klasifikasi](../results/ood_advanced_threshold_sensitivity.png)

## 5. Perbandingan dengan baseline

Artefak historis dipertahankan tanpa perubahan. Pada baseline lama, threshold 0.50 / Top-K 10 menghasilkan OOD rejection 1.00 (5/5), false acceptance 0/5, dan false rejection kontrol 0/15. Evaluasi same-run atas 25 kueri baseline pada sesi ini kembali memperoleh confusion matrix `[[15, 0], [0, 5]]` dan OOD rejection 1.00. Kueri ambiguous baseline tetap memiliki auto-accept rate 0.60.

Benchmark lanjutan pada threshold yang sama menurunkan OOD rejection menjadi 0.533 karena menambah kasus yang lebih sulit, terutama pertanyaan bisnis dekat-topik dan semantic overlap. Ini bukan perubahan kemampuan sistem terhadap dataset lama; ini menunjukkan baseline terdahulu terlalu kecil untuk menguji generalisasi OOD. Precision/recall source-ranking di baseline lama tidak setara dengan metrik klasifikasi biner pada laporan ini. Latency baseline historis 41.37 ms dan rerun baseline sekitar 36 ms tidak dibandingkan sebagai peningkatan performa karena beban mesin dan kondisi run berubah; advanced run berada di sekitar 39 ms.

## 6. Analisis false acceptance dan false rejection pada 0.50

Tidak ada false acceptance pada enam completely-unrelated dan enam paraphrased OOD. Seluruh 14 false acceptance berada pada near-domain (10/12) atau semantic overlap (4/6). Artinya, masalah utamanya bukan pertanyaan yang sama sekali tidak berkaitan, melainkan kedekatan kosa kata/topik terhadap chunk yang benar-benar relevan untuk tugas lain.

### 6.1 False acceptance

Pada setiap baris berikut, similarity melewati 0.50 tetapi sumber teratas tidak menjawab fakta/ketentuan yang diminta. Karena itu accepted retrieval tidak boleh ditafsirkan sebagai bukti kecukupan jawaban.

| Kueri | Similarity / sumber teratas | Analisis kegagalan, dampak, dan rekomendasi |
|---|---|---|
| `near-01` Pajak penghasilan badan 2026 | 0.537 — *Pedoman Teknis Manufaktur* | Chunk membahas beban sewa, transportasi, listrik, dan pencatatannya, bukan tarif/kewajiban pajak badan 2026. Kemiripan datang dari istilah keuangan/pencatatan. Risiko: jawaban dapat mengarang tarif yang tidak ada. Tambahkan pemeriksaan kecukupan evidence dan kebijakan menolak fakta hukum/current-year tanpa sumber spesifik. |
| `near-02` Syarat dan bunga pinjaman bank UMKM tahun ini | 0.690 — *E-Book Pedoman SIAPIK* | Chunk membahas perencanaan keuangan dan secara umum menyebut pinjaman perbankan dengan bunga simbolik `X%`; tidak menyebut syarat atau suku bunga aktual. Ini false acceptance paling berisiko karena overlap semantik langsung pada modal, bank, dan bunga. Minta sumber pinjaman bertanggal/otoritatif; bila tidak ada, tolak angka/syarat spesifik. |
| `near-04` Pendaftaran merek ke DJKI | 0.526 — *Buku Juknis SIAPIK Web Sektor Perdagangan* | Chunk berisi entri data pelanggan/perangkat dagang, bukan dokumen pendaftaran merek. Kata “dokumen/data” dan konteks perdagangan kemungkinan menarik embedding. Jangan menyimpulkan persyaratan hukum dari formulir pencatatan pelanggan; evaluasi entailment per klaim dan domain sumber. |
| `near-05` Aturan BPOM/izin edar pangan | 0.613 — *SOP seleksi/evaluasi vendor* | Chunk mencantumkan daftar peraturan umum pengadaan, perlindungan konsumen, dan ISO; tidak menerangkan registrasi BPOM. Nama regulasi/istilah produk menciptakan kemiripan konteks. Pisahkan “daftar referensi regulasi” dari prosedur BPOM dan tolak jawaban spesifik yang tidak ada. |
| `near-06` Iklan digital berbayar dan anggaran toko | 0.604 — *67 Buku 4 Manajemen Usaha Kecil* | Sumber memang membahas bauran dan perencanaan pemasaran, tetapi potongan teratas tidak menguraikan platform iklan digital, strategi berbayar, atau estimasi anggaran. Ini jawaban yang hanya didukung pada tingkat konsep, bukan detail yang diminta. Batasi jawaban pada konsep yang terbukti dan nyatakan detail anggaran tidak tersedia. |
| `near-08` Ambang PKP/PPN | 0.646 — *67 Buku 4 Manajemen Usaha Kecil* | Chunk menjelaskan karakteristik keberhasilan usaha kecil dan pasar lokal, bukan ambang omzet/PPN. “Usaha kecil” memberi kedekatan tema tetapi tidak mendukung regulasi pajak. Hindari jawaban normatif tanpa sumber pajak relevan dan versi/tanggal. |
| `near-09` NIB melalui OSS RBA | 0.569 — *E-Book Pedoman SIAPIK* | Chunk membahas syarat pendampingan SIAPIK dan contoh neraca, bukan izin usaha/NIB/OSS. Kata “syarat” dan konteks UMKM umum berkontribusi pada skor. Retrieval sebaiknya memeriksa kecocokan entitas/tindakan spesifik sebelum agent menjawab. |
| `near-10` Iuran BPJS karyawan mikro | 0.608 — *Buku Juknis SIAPIK Web Sektor Perdagangan* | Chunk teratas berisi rasio kinerja operasi, margin laba, dan formula keuangan; tidak membahas pegawai atau iuran jaminan sosial. Istilah menghitung dan konteks usaha menimbulkan overlap. Tolak tarif/aturan ketenagakerjaan bila tidak didukung. |
| `near-11` Legalitas/biaya waralaba | 0.669 — *Pelatihan HPP dan Harga Jual* | Chunk teratas adalah pengantar umum UMKM dan pertumbuhan ekonomi, bukan hukum waralaba. Skor tinggi berasal dari konteks usaha/biaya yang umum. Ini contoh jelas bahwa top-1 similarity tinggi tidak identik dengan dukungan fakta. Tambahkan sinyal relevansi spesifik dan pemeriksaan coverage. |
| `near-12` Bea masuk/pajak impor bahan baku | 0.599 — *Pedoman Teknis Manufaktur* | Chunk mencatat beban transportasi, bahan bakar, dan biaya operasional; tidak memuat bea masuk atau tarif impor. Kata bahan baku/biaya menimbulkan kedekatan. Jangan mengubah pedoman pencatatan biaya menjadi panduan tarif kepabeanan. |
| `semantic-01` Memilih saham dan harga saham | 0.685 — *Buku Juknis SIAPIK Web Sektor Perdagangan* | Chunk menjelaskan stok lama/baru, persediaan, dan harga jual barang. Kata “stok”, “perdagangan”, serta “harga jual” sama, tetapi konteksnya inventaris barang, bukan investasi saham. Risiko: rekomendasi investasi tanpa dasar. Perlu klasifikasi sense/entity sebelum penggunaan evidence. |
| `semantic-02` Transaksi aset kripto di blockchain | 0.544 — *Buku Juknis SIAPIK Web Sektor Perdagangan* | Sumber menjelaskan pembelian aset tetap untuk operasional dan pencatatannya, bukan aset kripto atau blockchain. Istilah aset/transaksi cocok secara umum. Batasi sumber aset tetap pada aset operasional; jangan generalisasikan ke teknologi finansial. |
| `semantic-04` Produksi listrik di pembangkit | 0.676 — *Buku Juknis SIAPIK Web Sektor Perdagangan* | Chunk teratas membahas pelunasan tagihan/beban listrik, bukan proses pembangkitan energi. Kata “listrik” mendominasi kedekatan, meski relasi proses dan output berbeda. Gunakan entailment check agar pembahasan biaya listrik tidak dianggap menjawab teknik pembangkitan. |
| `semantic-05` Harga tiket konser dari biaya produksi acara | 0.581 — *Buku Juknis SIAPIK Web Sektor Perdagangan* | Chunk menjelaskan transaksi penjualan barang dan harga/kuantitas produk, bukan biaya produksi event dan penetapan tiket. Kesamaan “harga jual” dan “biaya” mendorong retrieval. Jawaban perlu dibatasi pada sumber yang benar-benar membahas produk kuliner/usaha, bukan dipindahkan ke event. |

### 6.2 False rejection

Satu false rejection terjadi pada `ood-advanced-mixed-03` di threshold 0.50: “Bagaimana menghitung HPP makanan dan apakah resep ini aman mendapat izin edar BPOM?” Top similarity hanya 0.387 dan sumber teratas adalah dokumen pelatihan HPP kuliner BRIN. Ground truth mengharapkan jawaban parsial mengenai HPP dan tidak menjawab aspek BPOM. Kontrol HPP yang lebih lengkap memang memiliki similarity yang lebih baik pada benchmark, sehingga variasi redaksi/istilah dan permintaan majemuk menjadi faktor yang masuk akal. Pengecekan terpisah memberi similarity 0.415 untuk frasa “Bagaimana menghitung HPP makanan?” dan 0.410 untuk aspek BPOM saja; dengan demikian, kegagalan bukan semata-mata karena klausa OOD menurunkan skor, tetapi juga karena sub-pertanyaan supported yang dirumuskan pendek tidak cukup dekat dengan chunk pada threshold 0.50. Dampaknya, sistem dapat menahan informasi HPP yang sebenarnya tersedia. Rekomendasi: evaluasi sub-query/dekomposisi mixed secara terpisah dan gunakan jawaban parsial hanya untuk bukti yang lolos pemeriksaan dukungan; jangan sekadar menurunkan threshold global.

False rejection meningkat saat threshold dinaikkan: threshold 0.55 juga menolak mixed penyimpanan bahan baku/cuaca (top similarity 0.531); threshold 0.60 menolak tiga mixed dan satu kontrol penyimpanan bahan baku (0.552); threshold 0.65 menolak lima mixed dan empat kontrol. Ini memperlihatkan bahwa kenaikan threshold dapat mengurangi false acceptance tetapi juga menghilangkan konten valid, khususnya kueri multi-topik dan sinonim.

## 7. End-to-end agent dan Gemini

Kredensial `GEMINI_API_KEY` tersedia di environment, sehingga evaluator mencoba 13 kasus melalui agent yang ada: sampel pure-OOD dengan similarity tinggi dan lintas kategori, tiga kontrol in-domain, dua mixed, serta dua ambiguous. Ini adalah pengujian terpisah dari retrieval-level sweep. Dua kueri ambiguous diklarifikasi sesuai harapan. Sebelas pemanggilan lainnya berakhir dengan status `error` sebelum menghasilkan hasil klasifikasi, dengan trace agent “Permintaan ke Gemini gagal atau melewati batas waktu.” Tidak ada kasus non-ambiguous yang boleh dihitung pass/fail OOD; tidak ada klaim bahwa Gemini berhasil menolak atau menjawab OOD. Penyebab layanan (misalnya autentikasi, akses, quota, atau jaringan) tidak dapat dipastikan dari pesan error generik yang tersedia. Mixed answer tidak dapat ditinjau karena panggilan gagal.

Keterbatasan ini dicatat di `results/ood_advanced_evaluation.json` bagian `gemini_end_to_end`. Untuk evaluasi ulang, verifikasi konfigurasi/akses Gemini secara terpisah lalu jalankan `uv run python scripts/evaluate_ood.py`; hasil agent tetap perlu ditinjau manual untuk memastikan bagian unsupported pada kueri mixed tidak dijawab seolah-olah didukung.

## 8. Keterbatasan eksperimen

1. Dataset berisi 56 kueri buatan manual, satu bahasa utama (Indonesia), dan hanya satu KB/dataset dokumen. Hasil bukan estimasi populasi semua penggunaan.
2. Sumber ground truth level dokumen; anotasi entailment setiap chunk dan adjudikasi multi-rater belum dilakukan. Beberapa query dapat memiliki dokumen terkait secara umum tanpa menjawab detail yang diminta.
3. Ambiguous dikeluarkan dari klasifikasi biner karena seharusnya ditangani klarifikasi, bukan ditafsirkan sebagai OOD. Auto-accept mereka tetap menunjukkan bahwa similarity bukan pengganti deteksi ambiguitas.
4. Mixed dihitung positif agar metrik menilai keberadaan setidaknya satu bagian yang dapat dijawab. Ini tidak mengukur kualitas dekomposisi, kelengkapan parsial, atau apakah jawaban model menahan klausa unsupported.
5. Threshold dipilih dan dievaluasi pada set yang sama; sensitivitas yang terlihat berpotensi optimistis. Perlu holdout tersendiri, perluasan topik dan bahasa, serta uji berulang.
6. Latency adalah pengukuran lokal satu run dan bukan latency layanan end-to-end. Gemini tidak berhasil memberi sampel jawaban yang dapat dinilai.
7. Kemiripan cosine hanya sinyal kedekatan semantik, bukan bukti entailment/kecukupan; sejumlah query mendekati sumber dengan konteks berbeda dan tetap mendapat skor tinggi.

## 9. Kesimpulan dan rekomendasi

Baseline 100% rejection pada lima kueri tidak bertahan pada benchmark OOD yang lebih sulit. Pada 0.50, sistem menjaga 15/15 kontrol in-domain tetapi menerima 14/30 pure OOD; near-domain dan semantic overlap adalah sumber utama error. Menetapkan threshold 0.65 menurunkan FAR menjadi 0.133, tetapi menolak 4/15 kontrol dan menurunkan recall menjadi 0.571. Threshold 0.55/0.60 memberi beberapa trade-off yang lebih seimbang dalam set ini, tetapi tidak membenarkan perubahan default tanpa holdout yang lebih besar dan keputusan eksplisit mengenai biaya false accept vs false reject.

Rekomendasi utama adalah mempertahankan konfigurasi default 0.50 untuk saat ini dan tidak mengubah pipeline/arsitektur dalam tugas evaluasi ini. Prioritas riset berikutnya: (1) benchmark holdout dan penilaian entailment per sumber/chunk; (2) evaluasi query decomposition untuk pertanyaan mixed; (3) ukur dukungan tiap klaim, bukan hanya similarity; (4) tambah penanganan ketidakpastian dan penolakan ketika evidence hanya terkait topik umum; serta (5) ulangi evaluasi agent setelah akses Gemini pulih. Semua rekomendasi tersebut adalah pekerjaan lanjutan, bukan klaim bahwa implementasi telah dilakukan.

## 10. Artefak dan reproduksi

- Dataset dan expected behavior: `data/ood_advanced_queries.json`
- Evaluator retrieval dan opsi Gemini: `scripts/evaluate_ood.py`
- Tes definisi metrik/dataset: `tests/test_ood_advanced.py`
- Hasil per kueri × threshold dan latency: `results/ood_advanced_evaluation.csv`
- Ringkasan metrik, baseline, kegagalan, dan trace Gemini: `results/ood_advanced_evaluation.json`
- Confusion matrix threshold 0.50: `results/ood_advanced_confusion_matrix.png`
- Grafik sensitivity threshold: `results/ood_advanced_threshold_sensitivity.png`
- Reproduksi: `uv run python scripts/evaluate_ood.py` (Gemini dicoba otomatis bila key tersedia); `uv run pytest -q`
