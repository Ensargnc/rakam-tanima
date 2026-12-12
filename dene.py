"""Eğitilmiş ağı dener: test resimlerini terminalde çizer ve tahmini yazar.

Çalıştırma:  python dene.py       (önce: python egit.py)
"""
import os
import sys

import numpy as np

from veri import AGIRLIK_YOLU

# Koyudan açığa doğru karakterler: boşluk = siyah piksel, @ = beyaz piksel
PARLAKLIK = " .:-=+*#%@"


def ciz(resim):
    """(784,) boyutunda, 0-1 değerli bir resmi 28x28 karakterlik metne çevirir."""
    piksel = resim.reshape(28, 28)
    # 0-1 arasındaki değeri 0-9 arasında bir karakter sırasına çevir
    sira = np.rint(piksel * (len(PARLAKLIK) - 1)).astype(int)
    return "\n".join("".join(PARLAKLIK[s] for s in satir) for satir in sira)


def main(adet=5, agirlik_yolu=AGIRLIK_YOLU):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows terminalinde ✓ ✗ ve Türkçe harfler için

    if not os.path.exists(agirlik_yolu):
        print("Önce eğitim gerekli: python egit.py")
        return 1

    import veri
    from ag import SinirAgi

    ag = SinirAgi.yukle(agirlik_yolu)
    try:
        _, (X_test, y_test) = veri.mnist_yukle()
    except RuntimeError as hata:
        # İndirme hatasında uzun bir hata dökümü yerine sadece mesajı göster
        print(hata)
        return 1

    # Her çalıştırmada farklı resimler görmek için tohum vermiyoruz
    secilenler = np.random.default_rng().choice(len(X_test), size=adet, replace=False)
    olasiliklar = ag.ileri(X_test[secilenler])

    dogru_sayisi = 0
    for i, indeks in enumerate(secilenler):
        tahmin = int(olasiliklar[i].argmax())
        guven = 100 * olasiliklar[i, tahmin]
        gercek = int(y_test[indeks])
        isaret = "✓" if tahmin == gercek else "✗"
        dogru_sayisi += tahmin == gercek

        print(ciz(X_test[indeks]))
        print(f"Tahmin: {tahmin} (%{guven:.1f} emin) | Gerçek: {gercek} {isaret}")
        print("-" * 28)

    print(f"{adet} resimden {dogru_sayisi} tanesi doğru.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
