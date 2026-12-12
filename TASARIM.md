# Rakam Tanıyan Sinir Ağı: Tasarım

Tarih: 2026-12-13

## Neden
Amaç sinir ağının içinde ne olduğunu anlamak: nöronlar, ağırlıklar ve ağın
nasıl "öğrendiği". Bu yüzden hazır yapay zekâ kütüphanesi kullanılmayacak.
Öğrenmeyi sağlayan her adım bizim kodumuzda olacak.

## Hedefler
- Elle yazılmış rakamları (0-9) tanıyan bir sinir ağını sıfırdan yazmak.
- MNIST test setinde yaklaşık %97 doğruluk.
- Eğitim normal bir bilgisayarda birkaç dakikada bitsin.
- Kod okunarak öğrenilebilsin: kısa dosyalar, her adımda Türkçe açıklama.

## Hedef dışı (şimdilik)
- Fareyle rakam çizme arayüzü. Sonraki adım olabilir; robot projesindeki
  gibi bir web sayfası olarak yapılabilir.
- Evrişimli ağlar (CNN), PyTorch, TensorFlow.

## Olmaması gerekenler
- Anlaşılmayan "sihirli" kod. Kısa ama anlaşılmaz bir satır yerine
  uzun ama açık kod tercih edilir.

## Yaklaşımlar
- **A) Saf Python:** her şey görünür, ama eğitim saatler sürer ve veri
  küçültülmek zorunda kalınır.
- **B) NumPy + elle yazılmış öğrenme (SEÇİLDİ):** NumPy sadece matris
  hesabı yapar. İleri geçiş, geri yayılım (backpropagation) ve ağırlık
  güncellemesi bizim kodumuzda. Hızlı çalışır ve iyi sonuç verir.
- **C) Önce saf Python'la tek nöron, sonra NumPy:** en öğretici yol ama
  daha uzun sürer.

Kullanıcı B'yi seçti.

## Kararlar (Claude'un önerisi, düzeltilebilir)
- **Konum:** `C:\Users\emrec\rakam-tanima\`, robot projesinin yanında.
- **Bağımlılık:** sadece `numpy`.
- **Veri:** MNIST. İlk çalıştırmada bir kere indirilir, `veri/` klasöründe
  saklanır. Dosyaları (IDX biçimi) NumPy ile kendimiz okuruz.
- **Ağ yapısı:** 784 giriş (28×28 piksel) → 128 gizli nöron (ReLU) →
  10 çıkış (softmax). Kayıp: çapraz entropi. Öğrenme: mini-batch
  gradyan inişi (mini-batch SGD).
- **Dosyalar:**
  - `veri.py`: MNIST'i indirir, okur, pikselleri 0-1 arasına getirir.
  - `ag.py`: sinir ağı (ileri geçiş, geri yayılım, güncelleme).
  - `egit.py`: eğitim döngüsü. Her turda (epoch) kaybı ve doğruluğu
    yazar, öğrenilen ağırlıkları kaydeder.
  - `dene.py`: test setinden rastgele rakamları terminalde karakterlerle
    çizer, ağın tahminini yanına yazar.
  - `test_ag.py`: **gradyan kontrolü**. Geri yayılımın hesapladığı türevi
    sayısal türevle karşılaştırır. Hem hata yakalar hem de geri yayılımın
    neden doğru olduğunu gösterir.

## Kurucuya kalanlar
- Öğrenme hızı, batch boyutu, tur sayısı: %97 civarına ulaşacak makul
  değerler.
- MNIST'in hangi kaynaktan indirileceği (orijinal site sık sık
  erişilemiyor, bilinen bir yansı kullanılabilir).
