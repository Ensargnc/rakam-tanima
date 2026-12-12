"""Ağı kendi el yazınla eğitmek: çizimleri saklama ve canlı öğrenme.

Önemli fikir: FELAKET UNUTMA (catastrophic forgetting)
Ağı sadece senin birkaç çizimininle eğitseydik, ağırlıklar bu çizimlere
göre değişir ve ağ MNIST'te öğrendiklerini hızla unuturdu. Bunu önlemek için
her öğrenme adımında senin çizimlerine rastgele MNIST örnekleri karıştırıyoruz.
Böylece ağ hem yeni şeyi öğrenir hem eskisini tekrar eder.
"""
import os

import numpy as np

from ag import SinirAgi
from veri import AGIRLIK_YOLU, KISISEL_AGIRLIK_YOLU, KISISEL_VERI_YOLU


def ornekleri_yukle(yol=KISISEL_VERI_YOLU):
    """Kaydedilmiş çizimleri (X, y) olarak döner. Dosya yoksa boş diziler."""
    if not os.path.exists(yol):
        return np.zeros((0, 784)), np.zeros(0, dtype=np.int64)
    with np.load(yol) as dosya:
        return dosya["X"].astype(np.float64), dosya["y"].astype(np.int64)


def ornek_ekle(x, etiket, yol=KISISEL_VERI_YOLU):
    """Bir çizimi etiketiyle kaydeder. Toplam çizim sayısını döner."""
    X, y = ornekleri_yukle(yol)
    X = np.vstack([X, x.reshape(1, 784)])
    y = np.append(y, int(etiket))
    # Önce geçici dosyaya yaz, sonra adını değiştir. Yazarken program
    # kapanırsa eski kayıtların bozulmaz.
    gecici = yol + ".tmp.npz"
    np.savez(gecici, X=X, y=y)
    os.replace(gecici, yol)
    return len(y)


def karisik_batch(x, etiket, X_kisisel, y_kisisel, X_mnist, y_mnist, rng,
                  kisisel_sayisi=8, mnist_sayisi=32):
    """Öğrenme için bir grup oluşturur. İçinde şunlar var:
      - yeni çizim (asıl öğrenilecek şey),
      - senin eski çizimlerinden birkaçı (onları da unutmasın),
      - rastgele MNIST örnekleri (genel bilgisini unutmasın).
    """
    parcalar_X = [x.reshape(1, 784)]
    parcalar_y = [np.array([etiket])]

    k = min(kisisel_sayisi, len(y_kisisel))
    if k > 0:
        secilen = rng.choice(len(y_kisisel), size=k, replace=False)
        parcalar_X.append(X_kisisel[secilen])
        parcalar_y.append(y_kisisel[secilen])

    secilen = rng.choice(len(y_mnist), size=mnist_sayisi, replace=False)
    parcalar_X.append(X_mnist[secilen])
    parcalar_y.append(y_mnist[secilen])

    return np.vstack(parcalar_X), np.concatenate(parcalar_y).astype(np.int64)


def canli_ogren(ag, x, etiket, X_kisisel, y_kisisel, X_mnist, y_mnist,
                adim=10, ogrenme_hizi=0.05, rng=None):
    """Bir düzeltmeden öğrenir: "bu çizim aslında `etiket`".

    `egit.py`'deki eğitimin aynısı, sadece çok küçük ölçekte: birkaç kez
    ileri -> geri -> guncelle. Düzeltilen rakamın olasılığını önce ve sonra
    olarak döner, böylece öğrenmenin etkisi görülür.
    """
    rng = rng if rng is not None else np.random.default_rng()
    x = x.reshape(1, 784)
    once = float(ag.ileri(x)[0, etiket])

    for _ in range(adim):
        Xb, yb = karisik_batch(x, etiket, X_kisisel, y_kisisel, X_mnist, y_mnist, rng)
        ag.ileri(Xb)
        ag.guncelle(ag.geri(yb), ogrenme_hizi)

    sonra = float(ag.ileri(x)[0, etiket])
    return once, sonra


def ince_ayar(ag, X_kisisel, y_kisisel, X_mnist, y_mnist, adim=200, ogrenme_hizi=0.05, tohum=0):
    """Toplu sürüm: bütün kişisel çizimlerden birlikte öğrenir (olc.py kullanır).

    Her adımda 16 kişisel çizim ve 32 MNIST örneği kullanılır.
    """
    rng = np.random.default_rng(tohum)
    for _ in range(adim):
        k = rng.choice(len(y_kisisel), size=min(16, len(y_kisisel)), replace=False)
        m = rng.choice(len(y_mnist), size=32, replace=False)
        Xb = np.vstack([X_kisisel[k], X_mnist[m]])
        yb = np.concatenate([y_kisisel[k], y_mnist[m]])
        ag.ileri(Xb)
        ag.guncelle(ag.geri(yb), ogrenme_hizi)


def ag_yukle():
    """Kişisel ağ varsa onu, yoksa orijinali yükler. (ag, kisisel_mi) döner."""
    if os.path.exists(KISISEL_AGIRLIK_YOLU):
        return SinirAgi.yukle(KISISEL_AGIRLIK_YOLU), True
    return SinirAgi.yukle(AGIRLIK_YOLU), False
