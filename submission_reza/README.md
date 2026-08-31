# Proyek Pertama: Menyelesaikan Permasalahan Human Resources

## Identitas

- **Nama:** Muhammad Reza Pahlevi Harahap
- **Email:** rezaharahap180404@gmail.com
- **ID Dicoding:** Reza Harahap

## Business Understanding

### Latar Belakang

Jaya Jaya Maju merupakan perusahaan multinasional yang telah beroperasi sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan. Seiring berkembangnya perusahaan, departemen Human Resources menghadapi tingkat *attrition* atau keluarnya karyawan yang melebihi 10%. Kondisi tersebut dapat meningkatkan beban rekrutmen dan pelatihan, mengurangi kesinambungan pengetahuan di dalam tim, serta mengganggu produktivitas perusahaan.

Dataset karyawan yang tersedia memuat informasi demografis, pekerjaan, kompensasi, kepuasan, keseimbangan kehidupan dan pekerjaan, serta masa kerja. Data tersebut dapat digunakan untuk mengukur tingkat attrition, menemukan kelompok karyawan yang perlu mendapat perhatian, dan menyusun langkah retensi yang lebih terarah. Selain analisis deskriptif, proyek ini akan menghasilkan model klasifikasi sebagai alat bantu untuk memperkirakan risiko attrition. Hasil analisis dan prediksi kemudian dirangkum dalam business dashboard untuk mendukung pemantauan oleh departemen HR.

### Permasalahan Bisnis

Proyek ini berfokus pada beberapa pertanyaan berikut.

1. Berapa tingkat attrition pada data karyawan yang telah memiliki label?
2. Karakteristik demografis dan pekerjaan apa yang berkaitan dengan perbedaan tingkat attrition?
3. Bagaimana hubungan lembur, pendapatan, masa kerja, kepuasan kerja, dan keseimbangan kehidupan-kerja dengan attrition?
4. Kelompok karyawan mana yang perlu diprioritaskan dalam program retensi?
5. Seberapa baik model machine learning dapat mengidentifikasi karyawan yang berisiko mengalami attrition?
6. Bagaimana hasil analisis dan prediksi dapat disajikan melalui dashboard yang mudah dipantau oleh departemen HR?

Analisis yang dilakukan menunjukkan keterkaitan statistik dan pola pada data. Temuan tersebut tidak langsung dianggap sebagai hubungan sebab-akibat tanpa kajian lanjutan.

### Tujuan Proyek

1. Mengukur kondisi attrition menggunakan indikator yang konsisten dan mudah dipahami.
2. Mengidentifikasi faktor dan segmen karyawan yang memiliki tingkat attrition relatif tinggi.
3. Membangun model prediksi attrition dengan proses evaluasi yang menghindari kebocoran data.
4. Menghasilkan daftar risiko untuk data karyawan yang belum memiliki label attrition.
5. Menyediakan dashboard bagi HR untuk memonitor indikator dan faktor terkait attrition.
6. Menyusun rekomendasi tindakan berdasarkan hasil analisis.

### Cakupan Proyek

Proyek menggunakan dataset resmi Jaya Jaya Maju yang terdiri atas 1.470 baris dan 35 kolom. Cakupan pekerjaan meliputi:

- pemeriksaan kualitas, struktur, dan distribusi data;
- eksplorasi tingkat attrition berdasarkan karakteristik karyawan;
- persiapan fitur numerik dan kategorikal;
- pemisahan data berlabel untuk pelatihan dan pengujian model;
- penanganan ketidakseimbangan kelas hanya pada data pelatihan;
- perbandingan model baseline dan model kandidat;
- evaluasi menggunakan metrik yang sesuai untuk klasifikasi tidak seimbang;
- penyimpanan pipeline model dan pembuatan script prediksi;
- prediksi risiko pada 412 karyawan yang belum memiliki label attrition;
- pembuatan business dashboard; dan
- penyusunan kesimpulan serta rekomendasi untuk departemen HR.

Hasil model digunakan sebagai alat bantu prioritisasi, bukan sebagai dasar tunggal untuk mengambil keputusan ketenagakerjaan. Informasi sensitif dan faktor personal harus ditinjau secara adil serta mengikuti kebijakan perusahaan.

### Persiapan

**Sumber data:** [Dataset Karyawan Jaya Jaya Maju](https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee)

Setup environment:

```bash
# Direkomendasikan menggunakan Python 3.12
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Struktur utama proyek:

```text
submission_reza/
├── data/
│   ├── employee_data.csv
│   └── employee_dashboard.csv
├── dashboard/
│   └── hr_attrition.sqlite
├── model/
│   ├── attrition_pipeline.joblib
│   └── model_metadata.json
├── model_outputs/
├── src/
│   ├── eda_analysis.py
│   └── train_model.py
├── notebook.ipynb
├── prediction.py
├── README.md
├── requirements.txt
├── metabase.db.mv.db
├── Reza_Harahap_dicoding-dashboard.png
└── VIDEO_SCRIPT.md
```

## Ringkasan Data Understanding

Dataset berisi 1.470 karyawan dan 35 kolom tanpa baris duplikat. Kolom `Attrition` memiliki 412 nilai kosong, sedangkan kolom lainnya lengkap. Analisis attrition menggunakan 1.058 baris yang memiliki target: 179 karyawan keluar dan 879 bertahan, sehingga attrition rate pada data berlabel adalah 16,92%.

Temuan eksplorasi awal meliputi:

- karyawan dengan lembur memiliki attrition rate 31,92%, dibandingkan 10,79% pada karyawan tanpa lembur;
- jabatan Sales Representative memiliki attrition rate 43,10% atau 25 dari 58 karyawan;
- kelompok usia 18–25 tahun memiliki attrition rate 38,04%;
- karyawan dengan masa kerja 0–1 tahun memiliki attrition rate 34,59%, dibandingkan 8,33% pada masa kerja di atas 10 tahun; dan
- kuartil pendapatan terendah memiliki attrition rate 29,06%, dibandingkan 9,81% pada kuartil tertinggi.

Pada fitur kategorikal, `OverTime`, `JobRole`, `MaritalStatus`, dan `BusinessTravel` menunjukkan asosiasi yang signifikan secara statistik dengan attrition. Untuk fitur numerik, perbedaan terstandarisasi terbesar antara kelompok keluar dan bertahan ditemukan pada `TotalWorkingYears`, `JobLevel`, `MonthlyIncome`, `Age`, dan `StockOptionLevel`. Seluruh temuan merupakan pola asosiasi dan tidak langsung diartikan sebagai hubungan sebab-akibat.

## Modeling dan Evaluation

Data berlabel dibagi menjadi 80% data train dan 20% data test menggunakan stratifikasi. Seluruh proses imputasi, standardisasi, dan one-hot encoding dimasukkan ke dalam pipeline serta hanya di-fit menggunakan data train. `EmployeeId`, kolom konstan, `Gender`, dan `MaritalStatus` tidak digunakan sebagai fitur prediksi.

Tiga model dibandingkan menggunakan stratified 5-fold cross-validation. Model dipilih berdasarkan rata-rata PR-AUC karena target tidak seimbang. Calibrated Logistic Regression memberikan hasil terbaik dengan rata-rata PR-AUC 0,594 dan ROC-AUC 0,814 pada cross-validation.

Ambang klasifikasi dipilih dari out-of-fold prediction data train dengan memaksimalkan F2-score dan mensyaratkan precision minimal 40%. Pada test set yang tidak digunakan untuk pemilihan model maupun threshold, diperoleh:

- ROC-AUC: 0,809;
- PR-AUC: 0,531;
- recall attrition: 63,89%;
- precision attrition: 34,33%;
- F1-score attrition: 44,66%;
- accuracy: 73,11%; dan
- Brier score: 0,110.

Recall diprioritaskan karena model berfungsi sebagai alat penyaringan awal. Hasil berisiko tinggi tetap harus ditinjau oleh HR dan tidak boleh otomatis digunakan untuk mengambil keputusan terhadap karyawan. Model final mengidentifikasi 111 dari 412 data tanpa label sebagai prioritas risiko tinggi.

### Menjalankan Prediksi

```bash
python prediction.py --input data/employee_data.csv --output attrition_predictions.csv
```

CSV input harus memiliki seluruh fitur yang tercantum dalam `model/model_metadata.json`. Script menghasilkan `RiskProbability`, `PredictedAttrition`, dan `RiskCategory`.

## Business Dashboard

Business dashboard dibuat menggunakan Metabase v0.49.20 dan tersimpan dalam `metabase.db.mv.db`. Dashboard bernama **HR Attrition Analysis — Jaya Jaya Maju** dan menggunakan database SQLite `dashboard/hr_attrition.sqlite`.

Dashboard terdiri atas:

- KPI total karyawan, jumlah data berlabel, attrition rate, dan jumlah prioritas risiko tinggi;
- attrition rate berdasarkan lembur, masa kerja, kuartil pendapatan, jabatan, usia, dan departemen;
- distribusi kategori risiko untuk data tanpa label;
- permutation importance sebagai ringkasan kontribusi prediktif fitur; dan
- tabel 20 karyawan dengan skor risiko tertinggi untuk proses review HR.

Jalankan perintah berikut dari folder utama submission. Perintah ini hanya
me-*mount* file database dan folder sumber data; direktori `/app` bawaan image
Metabase tidak ditimpa.

```bash
docker run -d \
  -p 3000:3000 \
  --name metabase \
  -v "$(pwd)/metabase.db.mv.db:/metabase-data/metabase.db.mv.db" \
  -v "$(pwd)/dashboard:/app/dashboard" \
  -v "$(pwd)/plugins/sqlite.metabase-driver.jar:/plugins/sqlite.metabase-driver.jar" \
  -e MB_DB_TYPE=h2 \
  -e MB_DB_FILE=/metabase-data/metabase.db \
  metabase/metabase:v0.49.20
```

Sebagai cara paling sederhana, perintah yang sama juga sudah disediakan dalam
script berikut:

```bash
chmod +x run_metabase.sh
./run_metabase.sh
```

Alternatif menggunakan Docker Compose:

```bash
docker compose up -d
```

Buka `http://localhost:3000`, kemudian gunakan kredensial berikut:

```text
Email: root@mail.com
Password: root123
```

Database koneksi internal menggunakan path `dashboard/hr_attrition.sqlite`.
Folder lokal `dashboard` dipasang ke `/app/dashboard`, sehingga path tersebut
tetap dapat dibaca dari *working directory* bawaan Metabase tanpa mengganti
*entrypoint* image. File `plugins/sqlite.metabase-driver.jar` juga dipasang ke
folder plugin Metabase karena sumber data dashboard menggunakan SQLite.

Untuk menghentikan dashboard:

```bash
docker rm -f metabase
```

Screenshot dashboard tersedia pada `Reza_Harahap_dicoding-dashboard.png`. Seluruh 13 kartu dashboard telah diuji melalui API Metabase setelah aplikasi dimatikan dan dijalankan ulang dari struktur folder submission.

## Conclusion

Analisis menunjukkan bahwa masalah attrition Jaya Jaya Maju perlu menjadi prioritas departemen HR. Dari 1.058 karyawan yang memiliki label, sebanyak 179 karyawan mengalami attrition sehingga attrition rate mencapai 16,92%, lebih tinggi daripada batas 10% yang disebutkan dalam permasalahan bisnis.

Faktor pekerjaan dan segmen karyawan memperlihatkan perbedaan yang jelas. Karyawan yang melakukan lembur memiliki attrition rate 31,92%, dibandingkan 10,79% pada karyawan tanpa lembur. Berdasarkan jabatan, Sales Representative memiliki tingkat tertinggi sebesar 43,10%, disusul Laboratory Technician sebesar 26,06%. Risiko juga terkonsentrasi pada fase awal hubungan kerja: karyawan dengan masa kerja 0–1 tahun memiliki attrition rate 34,59%, sedangkan kelompok di atas 10 tahun hanya 8,33%.

Pola serupa terlihat pada usia dan pendapatan. Kelompok usia 18–25 tahun memiliki attrition rate 38,04%. Kuartil pendapatan terendah memiliki attrition rate 29,06%, sedangkan kuartil tertinggi 9,81%. Hasil ini menunjukkan bahwa strategi retensi sebaiknya memprioritaskan beban kerja, pengalaman awal karyawan, jabatan berisiko tinggi, dan daya saing kompensasi.

Calibrated Logistic Regression memberikan performa terbaik pada cross-validation dengan PR-AUC 0,594 dan ROC-AUC 0,814. Pada test set yang tidak digunakan untuk pemilihan model maupun threshold, model memperoleh ROC-AUC 0,809, PR-AUC 0,531, dan recall attrition 63,89%. Model final mengidentifikasi 111 dari 412 karyawan tanpa label sebagai prioritas risiko tinggi. Hasil tersebut cukup berguna sebagai alat screening awal, tetapi precision 34,33% berarti setiap hasil tetap memerlukan peninjauan manusia dan tidak boleh menjadi dasar keputusan otomatis.

### Rekomendasi Action Items

1. **Kendalikan lembur melalui pilot 90 hari.** HR perlu meninjau distribusi lembur per departemen dan jabatan, menerapkan persetujuan lembur, serta mengevaluasi kebutuhan kapasitas tim. Pilot diprioritaskan pada kelompok dengan frekuensi lembur tinggi. Pantau proporsi karyawan lembur, pulse survey beban kerja, dan attrition secara bulanan.
2. **Perkuat retensi pada tahun pertama.** Terapkan onboarding terstruktur, buddy atau mentor, serta check-in pada hari ke-30, 60, 90, 180, dan 365. Program ini diprioritaskan karena masa kerja 0–1 tahun memiliki attrition rate 34,59%.
3. **Buat intervensi khusus untuk jabatan berisiko.** Lakukan stay interview pada Sales Representative dan Laboratory Technician untuk memeriksa target kerja, beban kerja, jalur karier, dukungan manajer, dan sistem insentif. Bandingkan hasil program setiap kuartal dengan attrition rate awal masing-masing jabatan.
4. **Tinjau daya saing kompensasi.** Lakukan salary benchmarking serta pemeriksaan keadilan internal, khususnya pada kelompok pendapatan bawah. Hasil analisis menunjukkan attrition rate 29,06% pada kuartil pendapatan terendah, dibandingkan 9,81% pada kuartil tertinggi.
5. **Gunakan model sebagai sistem triase, bukan keputusan otomatis.** HR dapat meninjau kelompok risiko tinggi bersama informasi kontekstual, melakukan percakapan sukarela, dan menawarkan dukungan yang relevan. Skor tidak boleh digunakan untuk pemutusan hubungan kerja, pengurangan kesempatan, atau tindakan diskriminatif.
6. **Bangun tata kelola model.** Evaluasi precision, recall, PR-AUC, Brier score, drift data, dan kesenjangan performa antarkelompok minimal setiap kuartal. Threshold dapat disesuaikan dengan kapasitas tindak lanjut HR, dan model harus dilatih ulang ketika performa atau distribusi data berubah secara material.
