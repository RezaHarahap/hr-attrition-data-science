# Naskah Video Submission — HR Attrition Analysis

**Nama file video:** `Reza_Harahap_dicoding-video.mp4`  
**Target durasi:** 4 menit 30 detik–4 menit 50 detik

## 00:00–00:30 — Pembukaan

Halo, saya Muhammad Reza Pahlevi Harahap. Pada proyek ini saya membantu departemen Human Resources Jaya Jaya Maju menganalisis tingginya attrition karyawan, membuat model prediksi risiko, dan menyajikan hasilnya melalui business dashboard.

Perusahaan memiliki lebih dari seribu karyawan dan menghadapi attrition rate di atas sepuluh persen. Tujuan proyek ini adalah mengukur kondisi attrition, menemukan kelompok yang perlu diprioritaskan, dan memberikan rekomendasi retensi berbasis data.

## 00:30–01:05 — Dataset dan Metodologi

Dataset terdiri atas 1.470 karyawan dan 35 kolom. Tidak ditemukan data duplikat. Kolom Attrition memiliki 412 nilai kosong, sehingga analisis aktual menggunakan 1.058 data yang sudah memiliki label. Sementara itu, 412 data tanpa label digunakan sebagai data prediksi setelah model selesai dibuat.

Saya memisahkan data train dan test sebelum melakukan preprocessing. Imputasi, standardisasi, dan one-hot encoding ditempatkan dalam pipeline agar tidak terjadi data leakage. Employee ID, kolom konstan, Gender, dan Marital Status tidak digunakan sebagai fitur model.

## 01:05–02:15 — Penjelasan Dashboard

[Tampilkan bagian KPI dashboard]

Pada bagian atas dashboard terdapat empat indikator. Total dataset berisi 1.470 karyawan, 1.058 di antaranya memiliki label attrition, attrition rate aktual sebesar 16,92 persen, dan model menandai 111 karyawan tanpa label sebagai prioritas risiko tinggi.

[Arahkan ke grafik lembur]

Perbedaan paling jelas terlihat pada lembur. Karyawan yang lembur memiliki attrition rate 31,92 persen, sedangkan karyawan tanpa lembur hanya 10,79 persen.

[Arahkan ke grafik masa kerja dan pendapatan]

Karyawan dengan masa kerja nol sampai satu tahun memiliki attrition rate 34,59 persen. Angka ini terus menurun hingga 8,33 persen pada masa kerja di atas sepuluh tahun. Kuartil pendapatan terendah juga memiliki attrition rate 29,06 persen, dibandingkan 9,81 persen pada kuartil tertinggi.

[Arahkan ke grafik jabatan dan usia]

Berdasarkan jabatan, Sales Representative memiliki attrition rate tertinggi sebesar 43,10 persen, lalu Laboratory Technician sebesar 26,06 persen. Kelompok usia 18 sampai 25 tahun juga mencatat attrition rate tertinggi, yaitu 38,04 persen.

Temuan-temuan tersebut merupakan asosiasi dalam data dan tidak langsung membuktikan hubungan sebab-akibat.

## 02:15–03:15 — Model Machine Learning

Saya membandingkan Calibrated Logistic Regression, Random Forest, dan Extra Trees menggunakan stratified five-fold cross-validation. Model dipilih berdasarkan PR-AUC karena kelas attrition tidak seimbang.

Calibrated Logistic Regression memperoleh hasil terbaik dengan rata-rata PR-AUC 0,594 dan ROC-AUC 0,814 pada cross-validation.

Pada test set yang tidak digunakan untuk memilih model maupun threshold, model menghasilkan ROC-AUC 0,809, PR-AUC 0,531, recall 63,89 persen, precision 34,33 persen, dan F1-score 44,66 persen.

Threshold ditentukan menggunakan out-of-fold prediction pada data train dengan memprioritaskan recall. Karena precision masih terbatas, daftar risiko tinggi digunakan sebagai prioritas pemeriksaan oleh HR, bukan keputusan otomatis terhadap karyawan.

## 03:15–04:20 — Rekomendasi Action Items

Berdasarkan hasil analisis, saya memberikan beberapa rekomendasi.

Pertama, perusahaan dapat melakukan pilot pengendalian lembur selama 90 hari dan memantau beban kerja serta attrition setiap bulan.

Kedua, perusahaan perlu memperkuat retensi tahun pertama melalui onboarding terstruktur, program mentor, serta check-in pada hari ke-30, 60, 90, 180, dan 365.

Ketiga, HR dapat melakukan stay interview dan evaluasi target, jalur karier, serta insentif khususnya pada Sales Representative dan Laboratory Technician.

Keempat, perusahaan perlu melakukan salary benchmarking dan pemeriksaan keadilan kompensasi, terutama pada kelompok pendapatan bawah.

Terakhir, performa dan fairness model perlu dipantau minimal setiap kuartal. Skor model tidak boleh digunakan sebagai satu-satunya dasar keputusan yang merugikan karyawan.

## 04:20–04:40 — Penutup

Kesimpulannya, attrition Jaya Jaya Maju terkonsentrasi pada beberapa kelompok yang dapat diprioritaskan melalui intervensi HR yang lebih terarah. Dashboard membantu pemantauan, sedangkan model membantu proses screening awal secara konsisten.

Terima kasih.

## Checklist Rekaman

- Rekam pada resolusi minimal 1080p.
- Pastikan dashboard dapat dibaca dan kursor tidak bergerak terlalu cepat.
- Gunakan zoom browser sekitar 80–90% agar seluruh kartu penting terlihat.
- Jangan menampilkan password, URL sensitif, atau file pribadi.
- Gunakan suara yang jelas dan hindari musik yang menutupi narasi.
- Pastikan durasi tidak lebih dari lima menit.
