# Fareyle Rakam Çizme Arayüzü: Tasarım

Tarih: 2026-12-13

## Neden
Temel mantığı öğrenmek, kodu kurcalayıp test etmek ve neler yapılabildiğini
görmek. Arayüz başkalarına göstermek için değil. Önemli olan, kullanıcının
kendi yazdığı ağa (`ag.py`, `agirliklar.npz`) doğrudan bağlı olması.

## Hedefler
- Fareyle rakam çizilen bir pencere. Ağın tahmini çizerken canlı olarak güncellenir.
- 10 rakamın her biri için olasılık çubuğu. En yüksek olan vurgulanır.
- "Ağın gördüğü" önizlemesi: çizimin MNIST biçimine getirilmiş 28×28 hali, büyütülmüş.
- Çizimi MNIST biçimine getiren ön işleme kendi kodumuz ve testli.

## Hedef dışı
- Web sürümü.
- Kullanıcının çizimlerini kaydedip ağı onlarla yeniden eğitmek (sonraki fikir olabilir).

## Olmaması gerekenler
- Yeni bir kütüphane kurulması (Pillow, OpenCV vb.). Sadece Python'la gelen tkinter ve NumPy kullanılır.
- Ağı JavaScript'te ya da başka bir yerde yeniden yazmak. Arayüz `ag.py`'yi kullanır.

## Yaklaşımlar
- **A) tkinter penceresi (SEÇİLDİ):** kurulum gerektirmez, kullanıcının Python koduyla doğrudan çalışır.
- **B) Web sayfası:** paylaşılabilir ama ağı JS'te yeniden yazmak gerekir. Amaca göre dolaylı.
- matplotlib ile etkileşimli çizim: ek kurulum gerektirir ve çizim hissi kötü. Elendi.

## Kararlar (Claude'un önerisi, düzeltilebilir)
- **Dosyalar** (`rakam-tanima` klasöründe):
  - `onisleme.py`: `mnist_bicimine_getir(tuval) -> np.ndarray | None`. Girdi
    280×280, değerleri 0-1 olan çizim. Çıktı ağa verilecek (784,) dizi, ya da
    tuval boşsa `None`. Adımlar MNIST'in kendi hazırlanışını taklit eder:
    1. Çizimin dolu kısmını kırp (sınır kutusu).
    2. Uzun kenarı 20 piksel olacak şekilde, en-boy oranını koruyarak küçült
       (alan ortalamasıyla, NumPy'da elle).
    3. 28×28 siyah resme koy ve ağırlık merkezini (kütle merkezi) resmin
       ortasına getir.
  - `test_onisleme.py`: boş tuval `None` verir; çıktı (784,) ve 0-1 arasında;
    kütle merkezi ortaya yakın; köşeye çizilen bir şekil ile ortaya çizilen
    aynı şekil aynı sonucu verir; büyük ve küçük çizilen aynı şekil benzer
    sonuç verir.
  - `cizim.py`: tkinter penceresi. 280×280 siyah tuval, beyaz ve kalın yuvarlak
    fırça (MNIST'teki kalem kalınlığına yakın). Çizim aynı anda bir NumPy
    dizisine de işlenir (Pillow gerekmez). Ayrıca 10 olasılık çubuğu,
    önizleme ve "Temizle" düğmesi (kısayol: sağ tık ya da Delete).
- **Eksik ağırlık dosyası:** pencere açılmadan önce "Önce eğitim gerekli: python egit.py" mesajı verilir.
- **Test:** ön işleme otomatik testli. Pencerenin kendisi elle denenir (çizip bakarak).

## Kurucuya kalanlar
- Fırça kalınlığı, renkler, yerleşim ayrıntıları.
- Canlı güncellemenin ne sıklıkla yapılacağı (her fare hareketinde ya da kısa aralıklarla).
