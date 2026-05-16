from newspaper import Article
import os

# Daftar URL artikel berita (minimal 5 sumber berbeda)
urls = [
    "https://www.bbc.com/news/articles/clypr8p2lewo",
    "https://www.japantimes.co.jp/commentary/2026/05/15/world/ai-solving-debt-woes/",
    "https://www.cnbc.com/2026/05/12/google-races-put-gemini-at-center-of-android-before-apples-ai-reboot.html",
    "https://www.koreatimes.co.kr/business/tech-science/20260226/galaxy-s26-unveiled-as-multi-agent-ai-smartphone",
    "https://www.thestreet.com/shopping/ai-enabled-smart-glasses",
    "https://www.cnet.com/tech/mobile/humanes-ai-pin-failed-because-it-ignored-what-was-already-in-our-pockets/",
    "https://www.eetasia.com/openai-reportedly-eyes-ai-native-smartphone-market-with-2028-launch-plan/",
    "https://www.gsmarena.com/apple_to_build_ai_extension_system_for_thirdparty_models_in_ios_27_ipados_27_and_macos_27-news-72703.php",
]

# Buat folder untuk menyimpan dokumen
os.makedirs("documents", exist_ok=True)

for i, url in enumerate(urls, 1):
    print(f"Memproses artikel {i}: {url}")
    article = Article(url)
    try:
        article.download()
        article.parse()
        
        # Gabungkan judul dan teks artikel
        content = f"{article.title}\n\n{article.text}"
        
        # Simpan ke file .txt
        filename = f"documents/doc{i}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✓ Berhasil: {filename}")
        print(f"  Judul: {article.title[:50]}...")
        print(f"  Panjang teks: {len(article.text)} karakter")
    except Exception as e:
        print(f"✗ Gagal: {url} - {e}")

print("Selesai! Dokumen disimpan di folder 'documents/'")