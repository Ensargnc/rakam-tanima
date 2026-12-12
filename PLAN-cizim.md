# Fareyle Rakam Çizme Arayüzü: Uygulama Planı

> **Ajanlar için:** GEREKLİ BECERİ: Bu planı görev görev uygulamak için superpowers:subagent-driven-development (önerilen) ya da superpowers:executing-plans kullan. Adımlar takip için onay kutusu (`- [ ]`) biçiminde.

**Amaç:** Fareyle çizilen rakamı, kullanıcının kendi eğittiği ağın canlı olarak tahmin ettiği bir tkinter penceresi.

**Mimari:** `onisleme.py` 280×280 çizimi MNIST biçimine getirir (kırp → 20 piksele ölçekle → kütle merkezine göre 28×28'e ortala). `cizim.py` pencereyi kurar. Çizim hem ekrandaki tuvale hem bir NumPy dizisine işlenir. Her güncellemede dizi ön işlemeden geçer ve `SinirAgi.ileri` ile tahmin edilir.

**Teknoloji:** Python 3.14, NumPy, tkinter (Python'la gelir), unittest.

**Tasarım belgesi:** `TASARIM-cizim.md` (proje klasöründe)

## Genel Kurallar

- Proje klasörü: `C:\Users\emrec\OneDrive\Desktop\codeproje\rakam-tanima\`. Komutlar bu klasörde çalıştırılır.
- Yeni kütüphane kurulmaz (Pillow, OpenCV yok). Sadece NumPy ve tkinter kullanılır.
- Ağ yeniden yazılmaz. `ag.SinirAgi` ve `veri.AGIRLIK_YOLU` kullanılır.
- Türkçe adlar ve açıklamalar kullanılır. Kod açık yazılır, her adımın neden yapıldığı yorumda anlatılır (önceki projedeki gibi).
- Dosya yolları `veri.py`'deki sabitlerden alınır, göreli yol kullanılmaz.

## Gözden Geçirme Odağı

1. **Boş tuval ya da tek bir nokta:** Boş tuvalde hata çıkmaz, tahmin gösterilmez. Tek nokta da hata vermez. Testleri Görev 1 ve 2'de.
2. **Çok ince ve uzun çizim** (ör. düz bir "1"): Küçültmede genişlik 0 piksele düşmez, en az 1 piksel kalır. Testi Görev 1'de.
3. **Kenara taşan fırça:** Tuvalin kenarına çizmek dizinin dışına yazmaya çalışıp hata vermez. Testi Görev 2'de.
4. **Hızlı fare hareketi:** İki fare olayı arasında boşluk kalmaz, çizgi kesintisiz olur. Testi Görev 2'de.
5. **Ön işleme gerçek rakamları bozmamalı:** MNIST test resimleri büyütülüp tuvalin farklı yerlerine konunca, ön işlemeden sonra ağ yine yüksek doğruluk vermeli. Testi Görev 1'de.

---

### Task 1: Ön işleme (çizimi MNIST biçimine getirme)

**Dosyalar:**
- Oluştur: `onisleme.py`, `test_onisleme.py`

**Arayüz:**
- Üretir:
  - `kirp(resim: np.ndarray, esik: float = 0.1) -> np.ndarray | None`: değeri `esik` değerini aşan piksellerin sınır kutusu. Hiç yoksa `None`.
  - `olcekle(resim: np.ndarray, yeni_boy: int, yeni_en: int) -> np.ndarray`: alan ortalamasıyla yeniden boyutlandırır. Hem küçültmede hem büyütmede çalışır.
  - `ortala(resim: np.ndarray) -> np.ndarray`: en fazla 20×20 olan resmi, kütle merkezi (14, 14) noktasına en yakın düşecek şekilde 28×28 sıfır dizisine yerleştirir. Resim taşmaz.
  - `mnist_bicimine_getir(tuval: np.ndarray) -> np.ndarray | None`: kırp → uzun kenar 20 olacak şekilde, oranı koruyarak ölçekle (kısa kenar `max(1, round(...))`) → ortala → `(784,)`. Boş tuvalde `None` döner.

- [ ] **Adım 1: Başarısız testleri yaz**

```python
def test_kirp_bos_none(self):            self.assertIsNone(kirp(np.zeros((280, 280))))
def test_kirp_sinir_kutusu(self):        # tuval[50:90, 100:120] = 1
    self.assertEqual(kirp(t).shape, (40, 20))
def test_olcekle_birler_bir_kalir(self): # (40, 20) birler -> (20, 10), hepsi 1.0
def test_olcekle_toplam_oranli(self):    # rastgele (37, 23) -> (20, 12):
    self.assertAlmostEqual(c.sum(), r.sum() * (20/37) * (12/23))
def test_olcekle_buyutur(self):          # (1, 1) değeri 1 -> (20, 20) hepsi 1
def test_bos_tuval_none(self):           self.assertIsNone(mnist_bicimine_getir(np.zeros((280, 280))))
def test_cikti_bicimi(self):             # (784,), min >= 0, max <= 1
def test_kutle_merkezi_ortada(self):     # kütle merkezi satır ve sütunda 14'e uzaklığı < 1
def test_yer_fark_etmez(self):           # aynı şekil tuvalin sol üstüne ve sağ altına çizilir
    np.testing.assert_allclose(a, b)
def test_boyut_az_fark_eder(self):       # aynı şekil 2 kat büyük çizilir
    self.assertLess(np.abs(a - b).mean(), 0.05)
def test_ince_cizgi_kaybolmaz(self):     # tuval[20:260, 138:141] = 1  (dikey ince "1")
    self.assertGreater(c.reshape(28, 28).max(), 0.5)
def test_tek_nokta_hata_vermez(self):    # tuval[100, 100] = 1 -> (784,) döner
@unittest.skipUnless(os.path.exists(<veri klasöründeki t10k-images>), "MNIST yok")
def test_gercek_rakamlar_bozulmaz(self): # İlk 500 MNIST test resmi: her biri 5-9 kat büyütülüp
    # (olcekle ile) 280×280 tuvalde rastgele bir yere konur (tohum=0), sonra
    # mnist_bicimine_getir'den geçirilir. Kayıtlı ağın doğruluğu >= 0.93 olmalı.
    # (ağırlık dosyası yoksa skip)
```

- [ ] **Adım 2: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_onisleme -v`
Beklenen: `ModuleNotFoundError: No module named 'onisleme'`

- [ ] **Adım 3: `onisleme.py` dosyasını yaz**

`olcekle` iki "örtüşme matrisiyle" yapılır: `sonuc = Ry @ resim @ Rx.T`. Böylece küçültme de bir matris çarpımı olarak görünür. Bu kullanıcıya gösterilmesi güzel bir fikir.

```
def ortusme_matrisi(eski: int, yeni: int) -> (yeni, eski):
    s = eski / yeni                       # bir yeni pikselin eski piksel cinsinden genişliği
    i. yeni piksel eski eksende [i*s, (i+1)*s) aralığını kaplar
    M[i, j] = (bu aralığın [j, j+1) ile örtüşen uzunluğu) / s
```

Her satırın toplamı 1 olur. Böylece bir yeni piksel, kapladığı eski piksellerin ağırlıklı ortalaması olur.

`ortala`: kütle merkezi `(r, c) = (Σ i·p / Σ p, Σ j·p / Σ p)` ile bulunur. Sol üst köşe `round(14 - r)`, `round(14 - c)` alınır ve `[0, 28 - boy]` aralığına kırpılır.

- [ ] **Adım 4: Testlerin geçtiğini gör**

Çalıştır: `python -m unittest -v`
Beklenen: bütün testler `OK` (eski 27 + yeni testler). `test_gercek_rakamlar_bozulmaz` atlanmamalı, çünkü veri ve ağırlıklar mevcut.

- [ ] **Adım 5: Commit**

`git add onisleme.py test_onisleme.py TASARIM-cizim.md PLAN-cizim.md` → `git commit -m "Çizimi MNIST biçimine getiren ön işleme"`

---

### Task 2: Çizim penceresi

**Dosyalar:**
- Oluştur: `cizim.py`, `test_cizim.py`

**Arayüz:**
- Kullanır: `mnist_bicimine_getir` (Görev 1), `SinirAgi.yukle` ve `SinirAgi.ileri` (`ag.py`), `AGIRLIK_YOLU` (`veri.py`).
- Üretir:
  - `TUVAL_BOYU = 280`, `FIRCA_YARICAPI = 10`
  - `firca(tuval: np.ndarray, x: float, y: float, yaricap: float) -> None`: `(x, y)` merkezli diski 1.0 ile boyar (x sütun, y satır). Dizinin içinde kalır.
  - `firca_cizgi(tuval, x0, y0, x1, y1, yaricap) -> None`: iki nokta arasında, adım ≤ `yaricap / 2` olacak şekilde ardışık `firca` çağrıları yapar.
  - `tahmin_et(ag: SinirAgi, tuval: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None`: `(olasiliklar (10,), onizleme (28, 28))` döner. Boş tuvalde `None` döner.
  - `class CizimPenceresi(kok: tk.Tk, ag: SinirAgi)`: arayüz (elle denenir).
  - `main(agirlik_yolu: str = AGIRLIK_YOLU) -> int`: ağırlık dosyası yoksa `"Önce eğitim gerekli: python egit.py"` yazar ve `1` döner. Varsa pencereyi açar, kapanınca `0` döner.

- [ ] **Adım 1: Başarısız testleri yaz**

```python
def test_firca_merkez_boyanir_disari_boyanmaz(self):  # firca(t, 100, 50, 10)
    self.assertEqual(t[50, 100], 1.0); self.assertEqual(t[50, 115], 0.0)
def test_firca_kenarda_hata_vermez(self):             # firca(t, 0, 279, 10) ve firca(t, -5, 300, 10)
def test_firca_cizgi_bosluk_birakmaz(self):           # firca_cizgi(t, 20, 140, 260, 140, 10)
    self.assertTrue((t[140, 20:261] == 1.0).all())
def test_tahmin_bos_tuvalde_none(self):               # tahmin_et(ag, zeros) is None
def test_tahmin_bicimi(self):                         # küçük çizim -> olasılıklar (10,), toplam 1; önizleme (28, 28)
def test_agirlik_yoksa_mesaj(self):                   # main(agirlik_yolu="yok.npz") == 1, çıktıda "python egit.py"
```

`test_tahmin_*` testlerinde `SinirAgi(tohum=0)` kullanılır, kayıtlı dosya gerekmez.

- [ ] **Adım 2: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_cizim -v`
Beklenen: `ModuleNotFoundError: No module named 'cizim'`

- [ ] **Adım 3: `cizim.py` dosyasını yaz**

- `tkinter` yalnızca `CizimPenceresi` ve `main` içinde kullanılır. Testler pencere açmaz.
- Pencere yerleşimi: solda 280×280 siyah `Canvas`. Sağda 10 satır, her satırda rakam, çubuk (`Canvas` dikdörtgeni) ve yüzde var. En yüksek olasılıklı satır farklı renkte. Altında "Ağın gördüğü" başlıklı 140×140 önizleme (28×28'in 5 katı, piksel başına bir dikdörtgen ya da `PhotoImage` ile). En altta "Temizle" düğmesi.
- Olaylar: `<ButtonPress-1>` / `<B1-Motion>` ile çizilir (ekranda yuvarlak uçlu kalın çizgi ve dizide `firca_cizgi`). Tahmin, çizerken en fazla 50 ms'de bir güncellenir (`after` ile), fare bırakılınca da hemen güncellenir. `<Button-3>` ve `<Delete>` tuvali temizler.
- Pencere başlığı: "Rakam Çiz: ağın tahmini".

- [ ] **Adım 4: Testleri çalıştır**

Çalıştır: `python -m unittest -v`
Beklenen: bütün testler `OK`.

- [ ] **Adım 5: Pencereyi aç**

Çalıştır: `python cizim.py`
Beklenen: pencere hatasız açılır. (Pencereyi göremeyen biri için de bir kontrol yapılır: pencere `after(1500, kok.destroy)` ile kendiliğinden kapanacak şekilde bir kez açılır ve çıkış kodu 0 olmalı.) Gerçek çizim denemesini kullanıcı yapar.

- [ ] **Adım 6: Commit**

`git add cizim.py test_cizim.py` → `git commit -m "Fareyle rakam çizme penceresi"`
