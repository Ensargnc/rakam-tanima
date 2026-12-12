# Rakam Tanıyan Sinir Ağı: Uygulama Planı

> **Ajanlar için:** GEREKLİ BECERİ: Bu planı görev görev uygulamak için superpowers:subagent-driven-development (önerilen) ya da superpowers:executing-plans kullan. Adımlar takip için onay kutusu (`- [ ]`) biçiminde.

**Amaç:** MNIST rakamlarını yaklaşık %97 doğrulukla tanıyan, öğrenme kısmı tamamen elle yazılmış bir sinir ağı.

**Mimari:** 784 → 128 (ReLU) → 10 (softmax) boyutlarında iki katmanlı bir ağ. Kayıp çapraz entropi, öğrenme mini-batch gradyan inişi. NumPy sadece dizi ve matris hesabı için kullanılır. İleri geçiş, geri yayılım ve güncelleme bizim kodumuz.

**Teknoloji:** Python 3.14, NumPy. Testler için Python'un yerleşik `unittest` modülü kullanılır (ek kurulum gerekmez).

**Tasarım belgesi:** `C:\Users\emrec\rakam-tanima\TASARIM.md`

## Genel Kurallar

- Proje klasörü: `C:\Users\emrec\rakam-tanima\`. Bütün komutlar bu klasörde çalıştırılır.
- Tek dış bağımlılık `numpy`. PyTorch, TensorFlow, scikit-learn ve matplotlib kullanılmaz.
- Kod içi açıklamalar ve ekran mesajları Türkçe, değişken ve fonksiyon adları Türkçe (ASCII harflerle, ör. `gizli`, `ogrenme_hizi`).
- Kod açık olmalı: her matematik adımının üstünde ne yaptığını ve neden yaptığını anlatan kısa bir yorum bulunur. Okunamayan tek satırlık hileler yerine açık ve uzun kod yazılır.
- Hesaplar `float64` ile yapılır (gradyan kontrolü hassas olsun diye).
- Kullanıcı öğreniyor: her görevin sonunda, yeni yazılan kısmın ne işe yaradığı kullanıcıya 3-5 cümleyle anlatılır.

## Gözden Geçirme Odağı

1. **İnternet yok ya da indirme yarıda kesildi:** Türkçe ve anlaşılır bir hata mesajı verilmeli. Yarım kalmış dosya bırakılmamalı (önce `.tmp` adıyla indirilir, sonra yeniden adlandırılır). Testi Görev 1'de.
2. **Veri zaten indirilmişse** tekrar indirilmemeli. Testi Görev 1'de.
3. **Çok büyük çıkış değerleri** softmax'ta taşma (`inf`/`nan`) üretmemeli. Testi Görev 2'de.
4. **Son batch'in eksik kalması** (60000 sayısı 64'e tam bölünmez): eğitim hatasız çalışmalı ve her örnek tam bir kez kullanılmalı. Testi Görev 4'te.
5. **`dene.py` eğitimden önce çalıştırılırsa** hata dökümü (traceback) değil, "önce `python egit.py` çalıştır" mesajı çıkmalı. Testi Görev 5'te.

---

### Task 1 (Görev 1): Proje kurulumu ve veri okuma

**Dosyalar:**
- Oluştur: `veri.py`, `test_veri.py`, `.gitignore`

**Arayüz:**
- Üretir:
  - `idx_oku(yol: str) -> np.ndarray`: gzip'li IDX dosyasını okur. Resim dosyası için `(N, 28, 28)` boyutunda `uint8`, etiket dosyası için `(N,)` boyutunda `uint8` döner.
  - `indir(klasor: str = "veri") -> None`: 4 MNIST dosyasını indirir, var olanları atlar.
  - `mnist_yukle(klasor: str = "veri") -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]`: `((X_egitim, y_egitim), (X_test, y_test))` döner. `X` `(N, 784)` boyutunda, değerleri 0-1 arasında `float64`. `y` `(N,)` boyutunda `int64`. Eğitim için N=60000, test için N=10000.

- [ ] **Adım 1: Kurulum**

`git init`, `pip install numpy`, `.gitignore` içine `veri/`, `agirliklar.npz`, `__pycache__/` yaz.
Doğrulama: `python -c "import numpy; print(numpy.__version__)"` bir sürüm numarası yazdırmalı.

- [ ] **Adım 2: Başarısız testleri yaz** (`test_veri.py`)

Testler geçici bir klasörde (`tempfile.TemporaryDirectory`) elle sahte IDX dosyaları üretir. IDX biçimi şöyledir: 4 baytlık sihirli sayı (`0x00000803` resim, `0x00000801` etiket), ardından her boyut için 4 baytlık big-endian tamsayı, ardından ham `uint8` veriler. Dosya gzip ile sıkıştırılır.

```python
def test_resim_dosyasi_okunur(self):
    # 2 tane 28x28 resim, içerik 0..255 arası bilinen değerler
    ...
    sonuc = idx_oku(yol)
    self.assertEqual(sonuc.shape, (2, 28, 28))
    np.testing.assert_array_equal(sonuc, beklenen)

def test_etiket_dosyasi_okunur(self):
    ...  # etiketler [3, 7, 0]
    np.testing.assert_array_equal(idx_oku(yol), [3, 7, 0])

def test_indir_var_olan_dosyayi_atlar(self):
    # 4 dosya klasörde zaten var; urllib.request.urlretrieve mock'lanır
    indir(klasor)
    sahte_indirici.assert_not_called()

def test_indirme_hatasi_anlasilir_mesaj_verir_ve_yarim_dosya_birakmaz(self):
    # urlretrieve OSError fırlatacak şekilde mock'lanır
    with self.assertRaises(RuntimeError) as hata:
        indir(klasor)
    self.assertIn("indirilemedi", str(hata.exception))
    self.assertEqual(os.listdir(klasor), [])   # .tmp de kalmamalı

def test_mnist_yukle_normalize_eder(self):
    # klasöre 4 küçük sahte dosya yazılır (2 eğitim, 1 test örneği)
    (Xe, ye), (Xt, yt) = mnist_yukle(klasor)
    self.assertEqual(Xe.shape, (2, 784))
    self.assertEqual(Xe.dtype, np.float64)
    self.assertTrue(Xe.min() >= 0.0 and Xe.max() <= 1.0)
    self.assertAlmostEqual(Xe.max(), 1.0)      # 255 piksel 1.0 olmalı
    self.assertEqual(ye.dtype, np.int64)
```

- [ ] **Adım 3: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_veri -v`
Beklenen: `ModuleNotFoundError: No module named 'veri'` hatasıyla başarısız.

- [ ] **Adım 4: `veri.py` dosyasını yaz**

- Kaynak adres: `https://storage.googleapis.com/cvdf-datasets/mnist/` (orijinal LeCun sitesi sıkça erişilemiyor).
- Dosya adları: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`.
- `indir` her dosyayı önce `<ad>.tmp` olarak indirir, sonra `os.replace` ile asıl adına taşır. `OSError` olursa `.tmp` dosyasını siler ve `RuntimeError("MNIST indirilemedi: <ad>. İnternet bağlantını kontrol et.")` fırlatır.
- `idx_oku` gzip dosyasını açar, başlığı `struct.unpack(">I", ...)` ile okur ve geri kalanını `np.frombuffer(..., dtype=np.uint8).reshape(boyutlar)` ile dönüştürür.
- `mnist_yukle` önce `indir`'i çağırır, sonra resimleri `(N, 784)` boyutuna getirip 255'e böler.

- [ ] **Adım 5: Testlerin geçtiğini gör**

Çalıştır: `python -m unittest test_veri -v`
Beklenen: 5 test, `OK`.

- [ ] **Adım 6: Gerçek veriyle dene**

Çalıştır: `python -c "from veri import mnist_yukle; (a,b),(c,d)=mnist_yukle(); print(a.shape, b[:10], c.shape)"`
Beklenen: `(60000, 784) [5 0 4 1 9 2 1 3 1 4] (10000, 784)`

- [ ] **Adım 7: Commit**

```
git add .gitignore veri.py test_veri.py TASARIM.md PLAN.md
git commit -m "MNIST indirme ve okuma"
```

---

### Task 2 (Görev 2): Ağın ileri geçişi (tahmin yapma)

**Dosyalar:**
- Oluştur: `ag.py`, `test_ag.py`

**Arayüz:**
- Üretir:
  - `relu(z: np.ndarray) -> np.ndarray`
  - `softmax(z: np.ndarray) -> np.ndarray`: satır satır uygulanır, her satırın toplamı 1 olur.
  - `capraz_entropi(olasiliklar: np.ndarray, y: np.ndarray) -> float`: batch üzerinden ortalama kayıp.
  - `class SinirAgi(giris: int = 784, gizli: int = 128, cikis: int = 10, tohum: int = 0)`. Öznitelikleri: `W1 (giris, gizli)`, `b1 (gizli,)`, `W2 (gizli, cikis)`, `b2 (cikis,)`.
    - `ileri(X: np.ndarray) -> np.ndarray`: `(N, cikis)` olasılıklar döner. Geri yayılım için ara değerleri (`X`, `z1`, `a1`, `olasiliklar`) saklar.
    - `kayip(X, y) -> float`
    - `tahmin(X) -> np.ndarray`: `(N,)` boyutunda `int` sınıf numaraları.

- [ ] **Adım 1: Başarısız testleri yaz** (`test_ag.py`, `TestIleri` sınıfı)

```python
def test_relu_negatifleri_sifirlar(self):
    np.testing.assert_array_equal(relu(np.array([-2., 0., 3.])), [0., 0., 3.])

def test_softmax_satirlari_bire_toplanir(self):
    p = softmax(np.array([[1., 2., 3.], [0., 0., 0.]]))
    np.testing.assert_allclose(p.sum(axis=1), [1., 1.])
    np.testing.assert_allclose(p[1], [1/3, 1/3, 1/3])

def test_softmax_buyuk_degerlerde_tasmaz(self):
    p = softmax(np.array([[1000., 1001., 1002.]]))
    self.assertFalse(np.isnan(p).any())
    np.testing.assert_allclose(p, softmax(np.array([[0., 1., 2.]])))

def test_capraz_entropi_dogru_tahminde_kucuk(self):
    p = np.array([[0.9, 0.1], [0.2, 0.8]])
    self.assertAlmostEqual(capraz_entropi(p, np.array([0, 1])),
                           -(np.log(0.9) + np.log(0.8)) / 2)

def test_ileri_cikis_boyutu_ve_olasilik(self):
    ag = SinirAgi(giris=4, gizli=5, cikis=3, tohum=0)
    p = ag.ileri(np.random.default_rng(1).random((6, 4)))
    self.assertEqual(p.shape, (6, 3))
    np.testing.assert_allclose(p.sum(axis=1), np.ones(6))

def test_ayni_tohum_ayni_agirliklar(self):
    np.testing.assert_array_equal(SinirAgi(tohum=3).W1, SinirAgi(tohum=3).W1)
```

- [ ] **Adım 2: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_ag -v`
Beklenen: `ModuleNotFoundError: No module named 'ag'` hatasıyla başarısız.

- [ ] **Adım 3: `ag.py` dosyasını yaz**

- Başlangıç ağırlıkları He yöntemiyle verilir: `W = rng.normal(0, sqrt(2 / giris_sayisi), boyut)`, `rng = np.random.default_rng(tohum)`. Bias'lar sıfırdan başlar. Yorumda, ağırlıkların neden rastgele başladığı (hepsi aynı olsaydı her nöron aynı şeyi öğrenirdi) ve neden bu ölçekte seçildiği açıklanır.
- `softmax` taşmayı önlemek için her satırdan o satırın en büyük değerini çıkarır.
- `capraz_entropi` `log(0)` olmasın diye olasılıkları `1e-12` alt sınırıyla kırpar.
- İleri geçiş: `z1 = X @ W1 + b1`, `a1 = relu(z1)`, `z2 = a1 @ W2 + b2`, `olasiliklar = softmax(z2)`.

- [ ] **Adım 4: Testlerin geçtiğini gör**

Çalıştır: `python -m unittest test_ag -v`
Beklenen: 6 test, `OK`.

- [ ] **Adım 5: Commit**

```
git add ag.py test_ag.py
git commit -m "Sinir ağı: ileri geçiş"
```

---

### Task 3 (Görev 3): Geri yayılım, gradyan kontrolü ve güncelleme

**Dosyalar:**
- Değiştir: `ag.py`, `test_ag.py`

**Arayüz:**
- Kullanır: Görev 2'deki `SinirAgi`, `ileri`, `kayip`.
- Üretir:
  - `SinirAgi.geri(y: np.ndarray) -> dict[str, np.ndarray]`: son `ileri` çağrısındaki batch için ortalama kaybın gradyanlarını döner. Anahtarlar `"W1"`, `"b1"`, `"W2"`, `"b2"`. Her gradyan, ilgili parametreyle aynı boyuttadır.
  - `SinirAgi.guncelle(gradyanlar: dict, ogrenme_hizi: float) -> None`: `parametre -= ogrenme_hizi * gradyan`.

- [ ] **Adım 1: Başarısız testleri yaz** (`TestGeri` sınıfı)

```python
def test_gradyan_kontrolu(self):
    # Küçük ağ: giris=4, gizli=5, cikis=3, tohum=0; 7 örnek, etiketler 0..2
    # Her parametrenin her elemanı için merkezi fark:
    #   (kayip(p + eps) - kayip(p - eps)) / (2 * eps),  eps = 1e-5
    # Bu sayısal türev, geri()'nin bulduğu gradyanla karşılaştırılır:
    #   bagil_hata = |a - b| / max(1e-8, |a| + |b|)
    self.assertLess(en_buyuk_bagil_hata, 1e-6)   # 4 parametrenin her biri için

def test_gradyan_boyutlari(self):
    ...
    for ad in ["W1", "b1", "W2", "b2"]:
        self.assertEqual(g[ad].shape, getattr(ag, ad).shape)

def test_guncelleme_kaybi_dusurur(self):
    # Aynı küçük batch üzerinde ileri -> geri -> guncelle(0.1) adımları 50 kez tekrarlanır
    self.assertLess(son_kayip, ilk_kayip * 0.5)
```

- [ ] **Adım 2: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_ag.TestGeri -v`
Beklenen: `AttributeError: 'SinirAgi' object has no attribute 'geri'` hatasıyla başarısız.

- [ ] **Adım 3: `geri` ve `guncelle` metotlarını yaz**

Zincir kuralı adım adım uygulanır. Her satırın üstünde, bunun neden doğru olduğunu anlatan bir yorum bulunur (N = batch boyutu, `Y` = one-hot etiketler):

```
dz2 = (olasiliklar - Y) / N        # softmax + çapraz entropinin birleşik türevi
dW2 = a1.T @ dz2 ;  db2 = dz2.sum(axis=0)
da1 = dz2 @ W2.T
dz1 = da1 * (z1 > 0)               # ReLU'nun türevi: pozitifse 1, değilse 0
dW1 = X.T @ dz1  ;  db1 = dz1.sum(axis=0)
```

- [ ] **Adım 4: Testlerin geçtiğini gör**

Çalıştır: `python -m unittest test_ag -v`
Beklenen: 9 test, `OK`.

- [ ] **Adım 5: Commit**

```
git add ag.py test_ag.py
git commit -m "Sinir ağı: geri yayılım ve gradyan kontrolü"
```

---

### Task 4 (Görev 4): Eğitim, kaydetme ve yükleme

**Dosyalar:**
- Oluştur: `egit.py`, `test_egit.py`
- Değiştir: `ag.py`, `test_ag.py`

**Arayüz:**
- Kullanır: `SinirAgi.ileri/geri/guncelle/tahmin` (Görev 2-3), `mnist_yukle` (Görev 1).
- Üretir:
  - `SinirAgi.kaydet(yol: str) -> None` ve `SinirAgi.yukle(yol: str) -> SinirAgi` (classmethod). `np.savez` / `np.load` kullanılır. Katman boyutları ağırlık dizilerinin şeklinden okunur.
  - `dogruluk(ag: SinirAgi, X, y) -> float`: doğru tahminlerin oranı (0-1 arası).
  - `egit(ag, X, y, tur: int = 10, batch: int = 64, ogrenme_hizi: float = 0.1, tohum: int = 0, X_test=None, y_test=None) -> list[dict]`: Her turda veri karıştırılır ve batch'ler halinde işlenir. Her tur için `{"tur", "kayip", "egitim_dogruluk", "test_dogruluk"}` kaydı döner (`X_test` yoksa `test_dogruluk` `None` olur) ve bunu bir satır olarak ekrana yazar.
  - `python egit.py`: MNIST'i yükler, `SinirAgi(tohum=0)` oluşturur, varsayılan değerlerle eğitir, `agirliklar.npz` dosyasına kaydeder.

- [ ] **Adım 1: Başarısız testleri yaz**

```python
# test_ag.py
def test_kaydet_yukle_ayni_tahmin(self):
    # Geçici klasörde kaydet, sonra SinirAgi.yukle ile oku
    np.testing.assert_array_equal(ag2.tahmin(X), ag.tahmin(X))
    self.assertEqual(ag2.W1.shape, (4, 5))

# test_egit.py
def test_dogruluk(self):
    # tahmin()'i [0,1,1,2] döndüren bir sahte ağ, y = [0,1,2,2]
    self.assertAlmostEqual(dogruluk(sahte, X, np.array([0, 1, 2, 2])), 0.75)

def test_egitim_basit_veriyi_ogrenir(self):
    # 3 sınıf, 2 boyut, birbirinden iyi ayrılmış 3 Gauss kümesi, 301 örnek
    # (301 batch=64'e tam bölünmez, son batch'in eksik kalma durumu da denenir)
    gecmis = egit(SinirAgi(2, 16, 3, tohum=0), X, y, tur=30, batch=64, ogrenme_hizi=0.1)
    self.assertEqual(len(gecmis), 30)
    self.assertGreater(gecmis[-1]["egitim_dogruluk"], 0.9)
    self.assertLess(gecmis[-1]["kayip"], gecmis[0]["kayip"])

def test_her_ornek_turda_bir_kez_kullanilir(self):
    # ag.guncelle sayılır: 301 örnek ve batch=64 için tur başına 5 güncelleme olmalı
    self.assertEqual(guncelleme_sayisi, 5)
```

- [ ] **Adım 2: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_ag test_egit -v`
Beklenen: `kaydet` için `AttributeError`, `test_egit` için `ModuleNotFoundError` hatasıyla başarısız.

- [ ] **Adım 3: `kaydet`/`yukle` metotlarını ve `egit.py` dosyasını yaz**

Karıştırma için `np.random.default_rng(tohum).permutation` kullanılır. Ekrana yazılan satır şöyle görünür: `Tur  3/10 | kayıp 0.1234 | eğitim %96.5 | test %96.1`.

- [ ] **Adım 4: Testlerin geçtiğini gör**

Çalıştır: `python -m unittest -v`
Beklenen: bütün testler `OK`.

- [ ] **Adım 5: Gerçek eğitim**

Çalıştır: `python egit.py`
Beklenen: 10 satır ilerleme yazılır, son satırda test doğruluğu **%97 veya üstü** olur ve `agirliklar.npz` oluşur. %97'nin altında kalırsa önce `ogrenme_hizi` ya da `tur` ayarlanır, ağ yapısı değiştirilmez.

- [ ] **Adım 6: Commit**

```
git add ag.py test_ag.py egit.py test_egit.py
git commit -m "Eğitim döngüsü, kaydetme ve yükleme"
```

---

### Task 5 (Görev 5): Terminalde deneme

**Dosyalar:**
- Oluştur: `dene.py`, `test_dene.py`

**Arayüz:**
- Kullanır: `SinirAgi.yukle` (Görev 4), `mnist_yukle` (Görev 1).
- Üretir:
  - `ciz(resim: np.ndarray) -> str`: `(784,)` boyutunda ve 0-1 arası değerli bir resmi 28 satır × 28 karakterlik bir metne çevirir. Parlaklık sırası `" .:-=+*#%@"` şeklindedir (0 → boşluk, 1 → `@`).
  - `main(adet: int = 5, agirlik_yolu: str = "agirliklar.npz") -> int`: test setinden rastgele `adet` resim seçer. Her biri için resmi çizer, altına `Tahmin: 7 (%98.2 emin) | Gerçek: 7 ✓` (yanlışsa `✗`) yazar. Ağırlık dosyası yoksa `"Önce eğitim gerekli: python egit.py"` yazar ve `1` döner. Başarılıysa `0` döner.

- [ ] **Adım 1: Başarısız testleri yaz**

```python
def test_ciz_boyut(self):
    satirlar = ciz(np.random.default_rng(0).random(784)).split("\n")
    self.assertEqual(len(satirlar), 28)
    self.assertTrue(all(len(s) == 28 for s in satirlar))

def test_ciz_siyah_ve_beyaz(self):
    self.assertEqual(set(ciz(np.zeros(784)).replace("\n", "")), {" "})
    self.assertEqual(set(ciz(np.ones(784)).replace("\n", "")), {"@"})

def test_agirlik_yoksa_mesaj_verir(self):
    # stdout yakalanır, var olmayan bir yol verilir
    self.assertEqual(main(agirlik_yolu="yok.npz"), 1)
    self.assertIn("python egit.py", cikti)
```

- [ ] **Adım 2: Testlerin başarısız olduğunu gör**

Çalıştır: `python -m unittest test_dene -v`
Beklenen: `ModuleNotFoundError` hatasıyla başarısız.

- [ ] **Adım 3: `dene.py` dosyasını yaz** (`if __name__ == "__main__": sys.exit(main())`)

Windows terminalinde `✓`/`✗` karakterleri bozuk çıkarsa başta `sys.stdout.reconfigure(encoding="utf-8")` çağrılır.

- [ ] **Adım 4: Testleri ve programı çalıştır**

Çalıştır: `python -m unittest -v` (hepsi `OK`), ardından `python dene.py`.
Beklenen: 5 tane okunaklı rakam çizimi, her birinin altında tahmin satırı ve çoğunda `✓`.

- [ ] **Adım 5: Commit**

```
git add dene.py test_dene.py
git commit -m "Terminalde rakam çizip tahmin etme"
```
