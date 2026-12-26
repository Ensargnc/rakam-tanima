# Rakam Tanıyan Sinir Ağı

Elle çizilen rakamı tanıyan bir sinir ağı. TensorFlow veya PyTorch gibi hazır bir yapay zekâ kütüphanesi kullanılmadı. İleri geçiş, geri yayılım ve ağırlık güncellemesi sıfırdan yazıldı. NumPy yalnızca matris hesabı yapıyor.

![Ağ çizilen 2, 7 ve 3 rakamlarını çizim sırasında tahmin ediyor](gorsel/cizim.gif)

**Sonuç:** Eğitimde görmediği 10.000 MNIST rakamında **%97,65 doğruluk**.

## Ağın yapısı

```
784 giriş (28x28 piksel)  →  128 gizli nöron (ReLU)  →  10 çıkış (softmax)
```

Kayıp: çapraz entropi. Öğrenme: mini-batch gradyan inişi, 10 tur.

## Neler var?

- Fareyle rakam çizme, ağ çizerken tahmin eder
- "Bu rakam" düğmeleriyle ağa kendi el yazını öğretme ve geri alma
- Yeni şeyler öğrenirken eskiyi unutmasın diye çizimlerin arasına MNIST örnekleri karıştırma
- `olc.py`: ağın senin el yazında iyileşip iyileşmediğini, öğrenmediği çizimlerle ölçme
- Gradyan kontrolü: geri yayılımın hesapladığı türev, sayısal türevle karşılaştırılır

## Çalıştırma

```
pip install numpy
python egit.py     # MNIST'i indirir ve ağı eğitir
python cizim.py    # çizim penceresi
```

Testler: `python -m unittest`

## Dosyalar

| Dosya | İşi |
|---|---|
| `ag.py` | Sinir ağı |
| `veri.py` | MNIST'i indirme ve okuma |
| `egit.py` | Eğitim |
| `onisleme.py` | Çizimi MNIST biçimine getirme |
| `cizim.py` | Çizim penceresi |
| `kisisel.py`, `olc.py` | El yazından öğrenme ve ölçme |

## Sınırı

Küçük çizilen rakamlarda yanılabilir, rakamı alanı dolduracak kadar büyük çizmek gerekir. Yalnızca tek rakam tanır.

Kod, yapay zekâ desteğiyle geliştirildi.
