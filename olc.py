"""Ağ senin el yazında gerçekten iyileşti mi? Dürüstçe ölçer.

Çalıştırma:  python olc.py      (önce cizim.py ile en az 20 çizim kaydet)

EĞİTİM / TEST AYRIMI
Bir ağı, öğrendiği örneklerle sınamak, öğrenciye sınavda çalıştığı soruların
aynısını sormak gibidir: ezberlediyse de yüksek not alır. Gerçek başarıyı
görmek için çizimlerini ikiye ayırırız:
  - %80 eğitim: ağ sadece bunlardan öğrenir,
  - %20 test: ağ bunları hiç görmez, sadece sınav için kullanılır.
Ayrıca MNIST doğruluğuna da bakarız: yeni şeyler öğrenirken eskiyi unuttu mu?

DİKKAT: Burada ölçülen ağ, pencerede kullandığın kişisel ağ değil. O ağ
bütün çizimlerini (test olacakları da) zaten gördü, onunla dürüst ölçüm
yapılamaz. Bu yüzden orijinal ağın bir kopyasını sadece %80'lik kısımla
yeniden eğitip ("ince ayar") onu ölçüyoruz.
"""
import sys

import numpy as np

from ag import SinirAgi
from kisisel import ince_ayar, ornekleri_yukle
from veri import AGIRLIK_YOLU, KISISEL_VERI_YOLU

EN_AZ_CIZIM = 20


def tekillestir(X, y):
    """Aynı çizimin tekrarlarını atar. (X, y, atılan_sayısı) döner.

    Aynı çizimde düğmeye iki kez basılırsa çizim iki kez kaydedilir. Biri
    eğitime biri teste düşerse ağ test çizimini önceden görmüş olur ve
    ölçüm olduğundan iyi çıkar. Bu yüzden ayırmadan önce tekrarları atıyoruz.
    """
    _, ilk_gorulen = np.unique(X, axis=0, return_index=True)
    ilk_gorulen = np.sort(ilk_gorulen)  # kayıt sırasını koru
    return X[ilk_gorulen], y[ilk_gorulen], len(y) - len(ilk_gorulen)


def bol(X, y, oran=0.8, tohum=0):
    """Örnekleri karıştırıp eğitim ve test olarak ikiye ayırır."""
    sira = np.random.default_rng(tohum).permutation(len(y))
    sinir = int(round(len(y) * oran))
    egitim, test = sira[:sinir], sira[sinir:]
    return X[egitim], y[egitim], X[test], y[test]


def _dogruluk(ag, X, y):
    return float((ag.tahmin(X) == y).mean())


def olc(ag_yolu, X_kisisel, y_kisisel, X_mnist_egitim, y_mnist_egitim, X_mnist_test, y_mnist_test):
    """Orijinal ağ ile, sadece eğitim çizimleriyle ince ayar yapılmış ağı karşılaştırır."""
    X_kisisel, y_kisisel, tekrar_sayisi = tekillestir(X_kisisel, y_kisisel)
    X_egitim, y_egitim, X_test, y_test = bol(X_kisisel, y_kisisel)

    orijinal = SinirAgi.yukle(ag_yolu)
    ayarli = SinirAgi.yukle(ag_yolu)  # aynı yerden başla, sonra sadece bunu eğit
    ince_ayar(ayarli, X_egitim, y_egitim, X_mnist_egitim, y_mnist_egitim)

    return {
        "kisisel_once": _dogruluk(orijinal, X_test, y_test),
        "kisisel_sonra": _dogruluk(ayarli, X_test, y_test),
        "mnist_once": _dogruluk(orijinal, X_mnist_test, y_mnist_test),
        "mnist_sonra": _dogruluk(ayarli, X_mnist_test, y_mnist_test),
        "egitim_sayisi": len(y_egitim),
        "test_sayisi": len(y_test),
        "tekrar_sayisi": tekrar_sayisi,
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    X_kisisel, y_kisisel = ornekleri_yukle(KISISEL_VERI_YOLU)
    if len(y_kisisel) < EN_AZ_CIZIM:
        print(f"En az {EN_AZ_CIZIM} çizim gerekli, şu an {len(y_kisisel)}. "
              "python cizim.py ile çizip 'Bu rakam' düğmelerine bas.")
        return 1

    import veri

    try:
        (Xe, ye), (Xt, yt) = veri.mnist_yukle()
    except RuntimeError as hata:
        print(hata)
        return 1

    print(f"{len(y_kisisel)} çizimin var. Rakamlara göre: "
          + ", ".join(f"{r}:{int((y_kisisel == r).sum())}" for r in range(10)))
    s = olc(AGIRLIK_YOLU, X_kisisel, y_kisisel, Xe, ye, Xt, yt)

    if s["tekrar_sayisi"]:
        print(f"Aynı çizimin {s['tekrar_sayisi']} tekrarı ölçümden çıkarıldı.")
    print(f"\n{s['egitim_sayisi']} çizimle eğitildi, ağın hiç görmediği "
          f"{s['test_sayisi']} çizimle sınandı.")
    print("Not: 'İnce ayarlı kopya', pencerede kullandığın kişisel ağ değil. Orijinal ağdan\n"
          "başlayıp sadece eğitim çizimleriyle yeniden eğitilmiş bir kopya. Kişisel ağın\n"
          "test çizimlerini de gördüğü için onunla dürüst ölçüm yapılamaz.\n")
    print(f"{'':28}{'Orijinal ağ':>13}{'İnce ayarlı kopya':>19}")
    print(f"{'Senin el yazın (test)':28}{100 * s['kisisel_once']:>12.1f}%"
          f"{100 * s['kisisel_sonra']:>18.1f}%")
    print(f"{'MNIST (unuttu mu?)':28}{100 * s['mnist_once']:>12.1f}%"
          f"{100 * s['mnist_sonra']:>18.1f}%")
    if s["test_sayisi"] < 20:
        print(f"\nNot: test sadece {s['test_sayisi']} çizim, sonuç şansa bağlı olabilir. "
              "Daha çok çizdikçe ölçüm güvenilir hale gelir.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
