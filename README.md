Vector Space Model

- Cara Menjalankan Program

	1. Install library: `pip install nltk`
	2. Siapkan file dokumen di folder `documents/` dan daftarnya di `base.txt`
	3. Buat file query (contoh: `query1.txt`)
	4. Jalankan: `python vsm.py base.txt query1.txt`
	5. Output: `index.txt`, `weights.txt`, `response.txt`

- Penjelasan Singkat Algoritma

	> Preprocessing: tokenisasi, hapus stopword, stemming (Porter)
	> Pembobotan: TF-IDF
	> Kemiripan: Cosine similarity antara vektor dokumen dan query
	> Ranking: Urutkan dokumen dari similarity tertinggi

- Contoh Hasil Keluaran

	response.txt
	index.txt
	weights.txt
