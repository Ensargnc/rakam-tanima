"""Sinir ağını MNIST üzerinde eğitir ve ağırlıkları kaydeder.

Çalıştırma:  python egit.py
"""
import numpy as np

from ag import SinirAgi


def dogruluk(ag, X, y):
    """Doğru tahmin edilen örneklerin oranı (0 ile 1 arasında)."""
    return float((ag.tahmin(X) == y).mean())


def egit(ag, X, y, tur=10, batch=64, ogrenme_hizi=0.1, tohum=0, X_test=None, y_test=None):
    """Mini-batch gradyan inişi ile eğitir. Her tur için bir kayıt döner.

    Bir "tur" (epoch): bütün eğitim verisinin bir kez gözden geçirilmesi.
    Veri küçük gruplara (batch) bölünür ve her gruptan sonra ağırlıklar
    biraz güncellenir. 60.000 resimde bir tur = yaklaşık 938 küçük adım.
    """
    rng = np.random.default_rng(tohum)
    N = len(X)
    gecmis = []

    for t in range(1, tur + 1):
        # Her turda veriyi karıştırıyoruz. Ağ resimleri hep aynı sırayla
        # görürse bu sıraya alışabilir. Karışık sıra daha iyi öğrenir.
        sira = rng.permutation(N)

        toplam_kayip = 0.0
        for bas in range(0, N, batch):
            # Son grup daha küçük olabilir (ör. 301 = 4*64 + 45). Dilimleme
            # bunu kendiliğinden halleder: sira[256:320] sadece 45 eleman verir.
            secilen = sira[bas:bas + batch]
            Xb, yb = X[secilen], y[secilen]

            olasiliklar = ag.ileri(Xb)                 # 1. tahmin et
            toplam_kayip += _kayip_toplami(olasiliklar, yb)
            gradyanlar = ag.geri(yb)                   # 2. hatanın kaynağını bul
            ag.guncelle(gradyanlar, ogrenme_hizi)      # 3. ağırlıkları düzelt

        kayit = {
            "tur": t,
            "kayip": toplam_kayip / N,  # turdaki ortalama kayıp
            "egitim_dogruluk": dogruluk(ag, X, y),
            "test_dogruluk": dogruluk(ag, X_test, y_test) if X_test is not None else None,
        }
        gecmis.append(kayit)

        satir = (f"Tur {t:2d}/{tur} | kayıp {kayit['kayip']:.4f} | "
                 f"eğitim %{100 * kayit['egitim_dogruluk']:.1f}")
        if kayit["test_dogruluk"] is not None:
            satir += f" | test %{100 * kayit['test_dogruluk']:.1f}"
        print(satir, flush=True)

    return gecmis


def _kayip_toplami(olasiliklar, y):
    # Ortalama değil toplam: tur sonunda N'ye bölünce, gruplar farklı
    # boyutta olsa bile doğru ortalamayı verir.
    dogru = np.clip(olasiliklar[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(dogru).sum())


def main():
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows terminalinde Türkçe harfler için
    import veri

    print("Veri yükleniyor...")
    try:
        (X_egitim, y_egitim), (X_test, y_test) = veri.mnist_yukle()
    except RuntimeError as hata:
        # İndirme hatasında uzun bir hata dökümü yerine sadece mesajı göster
        print(hata)
        return 1
    print(f"{len(X_egitim)} eğitim, {len(X_test)} test resmi.\n")

    ag = SinirAgi(tohum=0)
    print(f"Eğitimden önce test doğruluğu: %{100 * dogruluk(ag, X_test, y_test):.1f} "
          "(rastgele tahmin, ~%10 beklenir)\n")
    egit(ag, X_egitim, y_egitim, X_test=X_test, y_test=y_test)

    ag.kaydet(veri.AGIRLIK_YOLU)
    print(f"\nAğırlıklar kaydedildi: {veri.AGIRLIK_YOLU}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
