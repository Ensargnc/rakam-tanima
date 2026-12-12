# Ağı Kendi El Yazınla Eğitmek: Uygulama Planı

> **Ajanlar için:** GEREKLİ BECERİ: superpowers:subagent-driven-development ya da superpowers:executing-plans. Adımlar `- [ ]` biçiminde.

**Amaç:** Çizim penceresinde "Bu rakam: X" düğmeleriyle canlı öğrenme ve kişisel gelişmeyi dürüstçe ölçen `olc.py`.

**Mimari:** Hesap kısmı `kisisel.py`'de, pencereden bağımsız ve testli: kayıt, karışık batch, canlı öğrenme, ince ayar. `cizim.py` bu fonksiyonları düğmelere bağlar. `olc.py` eğitim/test ayrımıyla orijinal ağı ince ayarlı ağla karşılaştırır.

**Teknoloji:** Python 3.14, NumPy, tkinter, unittest.

**Tasarım belgesi:** `TASARIM-kisisel.md`

## Genel Kurallar
- Proje klasörü `C:\Users\emrec\OneDrive\Desktop\codeproje\rakam-tanima\`. Yeni kütüphane kurulmaz.
- `agirliklar.npz` asla yazılmaz. Kişisel ağ `KISISEL_AGIRLIK_YOLU` dosyasına yazılır.
- Yollar `veri.py` sabitlerinden alınır. Türkçe adlar ve öğretici yorumlar kullanılır.
- Dosyalar yazıldıkça `code -r <dosya>` ile VS Code'da açılır (kullanıcı izliyor).

## Gözden Geçirme Odağı
1. **Hiç kişisel çizim yokken ilk düzeltme:** Karışık batch kişisel örnek olmadan da çalışmalı. Testi Görev 1'de.
2. **Kayıt dosyası yazılırken program kapanırsa** dosya bozulmamalı (önce `.tmp`, sonra `os.replace`). Testi Görev 1'de.
3. **Unutma:** Aynı rakamdan art arda 20 düzeltme yapılınca MNIST doğruluğu 2 puandan fazla düşmemeli. Testi Görev 1'de.
4. **Ölçümde sızıntı:** `olc` test çizimlerini eğitimde asla kullanmamalı. Testi Görev 3'te.
5. **Tuval boşken düğmeye basmak:** Hata vermemeli, "önce bir rakam çiz" demeli. Testi Görev 2'de.

---

### Task 1: Kişisel veri ve canlı öğrenme (`kisisel.py`)

**Dosyalar:** Değiştir `veri.py`, `.gitignore`. Oluştur `kisisel.py`, `test_kisisel.py`.

**Arayüz (üretir):**
- `veri.KISISEL_VERI_YOLU` (`kisisel_veri.npz`), `veri.KISISEL_AGIRLIK_YOLU` (`agirliklar-kisisel.npz`), proje klasöründe. İkisi de `.gitignore` içinde.
- `ornekleri_yukle(yol=KISISEL_VERI_YOLU) -> tuple[np.ndarray, np.ndarray]`: `(n, 784)` float64 ve `(n,)` int64. Dosya yoksa `(0, 784)` ve `(0,)`.
- `ornek_ekle(x: (784,), etiket: int, yol=KISISEL_VERI_YOLU) -> int`: ekler, `.tmp` + `os.replace` ile yazar, yeni toplamı döner.
- `karisik_batch(x, etiket, X_kisisel, y_kisisel, X_mnist, y_mnist, rng, kisisel_sayisi=8, mnist_sayisi=32) -> (X, y)`: yeni çizim + en fazla `kisisel_sayisi` rastgele eski kişisel çizim + `mnist_sayisi` rastgele MNIST örneği.
- `canli_ogren(ag, x, etiket, X_kisisel, y_kisisel, X_mnist, y_mnist, adim=10, ogrenme_hizi=0.05, rng=None) -> tuple[float, float]`: her adımda yeni bir karışık batch ile `ileri → geri → guncelle` yapar. Düzeltilen rakamın olasılığını önce ve sonra olarak döner.
- `ince_ayar(ag, X_kisisel, y_kisisel, X_mnist, y_mnist, adim=200, ogrenme_hizi=0.05, tohum=0) -> None`: toplu sürüm. Her adımda 16 kişisel + 32 MNIST örneği kullanılır.
- `ag_yukle() -> tuple[SinirAgi, bool]`: kişisel ağırlık varsa `(o, True)`, yoksa `(orijinal, False)`.

- [ ] **Adım 1: Başarısız testleri yaz** (`test_kisisel.py`)
  - `test_dosya_yoksa_bos`: şekiller `(0, 784)` ve `(0,)`
  - `test_ekle_ve_yukle`: geçici klasörde 2 ekleme, dönüş 1 sonra 2, okunan etiketler `[3, 7]`, `.tmp` kalmaz
  - `test_batch_kisisel_yokken`: boş kişisel veriyle `len(y) == 1 + 32` ve `y[0] == etiket`
  - `test_batch_kisisel_varken`: 20 kişisel örnekle `len(y) == 1 + 8 + 32`
  - `test_canli_ogren_olasiligi_artirir`: `SinirAgi(tohum=0)`, rastgele sahte MNIST (100 örnek). `sonra > once` ve dönen değerler ağın gerçek olasılıklarıyla tutarlı
  - `test_unutma_yok` (veri ve ağırlık yoksa atlanır): kayıtlı ağ, MNIST test setinden ilk 20 "7" sırayla `canli_ogren` ile verilir. MNIST testindeki ilk 2000 resimde doğruluk `>= önce - 0.02` olmalı
  - `test_ag_yukle_kisisel_yoksa_orijinal`: kişisel yol olmayan bir dosyaya yönlendirilir (mock), `kisisel_mi` False olmalı
- [ ] **Adım 2:** `python -m unittest test_kisisel` çalıştırılır. Beklenen: `ModuleNotFoundError`.
- [ ] **Adım 3:** Sabitler, `.gitignore` ve `kisisel.py` yazılır.
- [ ] **Adım 4:** `python -m unittest` çalıştırılır. Beklenen: hepsi `OK`, `test_unutma_yok` atlanmamış. Testleri geçiremeyen varsayılan değerler (adım, öğrenme hızı) ayarlanır ve kararlar kayda geçirilir.
- [ ] **Adım 5:** Commit: "Kişisel çizimler ve canlı öğrenme"

### Task 2: Pencereye "Bu rakam" düğmeleri (`cizim.py`)

**Arayüz:**
- Kullanır: Görev 1'in bütün fonksiyonları, `mnist_yukle`.
- Değişir: `CizimPenceresi(kok, ag, kisisel_mi=False, X_mnist=None, y_mnist=None, kayit_yolu=KISISEL_VERI_YOLU, agirlik_yolu=KISISEL_AGIRLIK_YOLU)`.
- Yeni metot: `etiketle(rakam: int) -> str | None`. Tuval boşsa "Önce bir rakam çiz" mesajı gösterir ve `None` döner. Doluysa kaydeder, `canli_ogren` çağırır, kişisel ağı kaydeder, ekranı günceller ve `"7: %12 → %89"` biçiminde bir metin döner.
- Başlıkta "Ağ: orijinal" ya da "Ağ: kişisel (N çizim)" yazar.
- `main()`: `ag_yukle` ve `mnist_yukle` ile açılır. Orijinal ağırlık da kişisel ağırlık da yoksa eski "önce eğitim" mesajı verilir.

- [ ] **Adım 1: Başarısız testleri yaz** (`test_cizim.py`, `TestEtiketle`). Gerçek `tk.Tk()` açılır, pencere gösterilmez (`withdraw`), sonra kapatılır. Kayıt ve ağırlık yolları geçici klasöre yönlendirilir.
  - `test_bos_tuvalde_etiketle`: `None` döner, dosya oluşmaz
  - `test_etiketle_kaydeder_ve_ogrenir`: tuvale çizgi çizilir, `etiketle(1)` metni `"1: %"` ile başlar ve `"→"` içerir. Kayıtta 1 örnek, kişisel ağırlık dosyası oluşmuş, başlıkta "kişisel (1 çizim)" yazar
  - `test_orijinal_dosya_degismez`: `etiketle` sonrası `agirliklar.npz` dosyasının değişiklik zamanı aynı kalır (dosya yoksa atlanır)
- [ ] **Adım 2:** RED.
- [ ] **Adım 3:** `cizim.py` değiştirilir. Pencereye 2 sıra × 5 olmak üzere "Bu rakam:" düğmeleri ve bir sonuç satırı eklenir.
- [ ] **Adım 4:** Testler GREEN. Duman testi: pencere açılır, kodla bir "1" çizilir, `etiketle(1)` çağrılır, metin yazdırılır, pencere kapatılır.
- [ ] **Adım 5:** Commit: "Pencerede canlı öğrenme düğmeleri"

### Task 3: Ölçüm (`olc.py`)

**Arayüz:**
- `bol(X, y, oran=0.8, tohum=0) -> (X_egitim, y_egitim, X_test, y_test)`: karıştırıp böler.
- `olc(ag_yolu, X_kisisel, y_kisisel, X_mnist_egitim, y_mnist_egitim, X_mnist_test, y_mnist_test) -> dict`: anahtarlar `kisisel_once`, `kisisel_sonra`, `mnist_once`, `mnist_sonra`, `egitim_sayisi`, `test_sayisi`. Orijinal ağdan başlar ve sadece eğitim kısmıyla `ince_ayar` yapar.
- `main() -> int`: 20'den az çizim varsa `"En az 20 çizim gerekli, şu an N."` yazar ve `1` döner. Yoksa tabloyu yazar ve `0` döner.

- [ ] **Adım 1: Başarısız testleri yaz** (`test_olc.py`)
  - `test_bol_boyut_ve_ayrik`: 50 örnek → 40 + 10. İndeksler kesişmez, aynı tohum aynı bölmeyi verir
  - `test_olc_test_cizimlerini_egitimde_kullanmaz`: `kisisel.ince_ayar` mock'lanır ve aldığı `X_kisisel`'deki satırların hiçbiri test kısmında olmaz
  - `test_olc_sonuc_anahtarlari`: küçük sahte veriyle değerlerin hepsi 0-1 arasında, sayılar doğru
  - `test_az_cizim_mesaji`: boş kişisel veriyle `main` `1` döner ve çıktıda "En az 20" yazar
- [ ] **Adım 2:** RED.
- [ ] **Adım 3:** `olc.py` yazılır.
- [ ] **Adım 4:** `python -m unittest` GREEN.
- [ ] **Adım 5:** Commit: "Kişisel gelişmeyi ölçen olc.py"
