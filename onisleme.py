"""Fareyle çizilmiş bir resmi, ağın eğitildiği MNIST biçimine getirir.

MNIST'teki her rakam şöyle hazırlanmıştır:
  1. Rakam, en-boy oranı korunarak 20x20'lik bir kutuya sığdırılmış.
  2. Sonra 28x28'lik resme, kütle merkezi resmin ortasına gelecek şekilde
     yerleştirilmiş.
Ağ sadece bu biçimdeki rakamları gördü. Köşeye, küçük ya da çok büyük
çizilmiş bir rakamı tanımakta zorlanır. Bu yüzden çizimi de aynı adımlardan
geçiriyoruz.
"""
import numpy as np

KUTU = 20   # rakamın sığdırıldığı kutu
BOYUT = 28  # son resmin boyu


def kirp(resim, esik=0.1):
    """Resmin boş kenarlarını atar: sadece çizim olan dikdörtgeni döner.

    Çizim yoksa None döner.
    """
    dolu = resim > esik
    satirlar = np.where(dolu.any(axis=1))[0]  # içinde en az bir dolu piksel olan satırlar
    sutunlar = np.where(dolu.any(axis=0))[0]
    if len(satirlar) == 0:
        return None
    return resim[satirlar[0]:satirlar[-1] + 1, sutunlar[0]:sutunlar[-1] + 1]


def ortusme_matrisi(eski, yeni):
    """Bir ekseni `eski` pikselden `yeni` piksele çeviren (yeni, eski) matris.

    Yeni piksellerin her biri eski eksende s = eski/yeni genişliğinde bir
    aralık kaplar. Örneğin 40 -> 20 küçültmede her yeni piksel 2 eski
    pikseli kaplar. M[i, j], j. eski pikselin i. yeni piksele katkısıdır:
    örtüşen uzunluk / s. Her satırın toplamı 1 olur, yani yeni piksel
    kapladığı eski piksellerin ağırlıklı ortalamasıdır.
    """
    s = eski / yeni
    bas = np.arange(yeni)[:, None] * s     # i. yeni pikselin başladığı yer  (yeni, 1)
    son = bas + s                          # ve bittiği yer
    j = np.arange(eski)[None, :]           # j. eski piksel [j, j+1) aralığında  (1, eski)
    ortusme = np.minimum(son, j + 1) - np.maximum(bas, j)
    return np.clip(ortusme, 0.0, None) / s


def olcekle(resim, yeni_boy, yeni_en):
    """Resmi alan ortalamasıyla yeniden boyutlandırır (küçültür ya da büyütür).

    Güzel bir fikir: yeniden boyutlandırma iki matris çarpımıdır.
    Ry @ resim  -> satırları yeni boya getirir
    ... @ Rx.T  -> sütunları yeni ene getirir
    """
    Ry = ortusme_matrisi(resim.shape[0], yeni_boy)
    Rx = ortusme_matrisi(resim.shape[1], yeni_en)
    return Ry @ resim @ Rx.T


def ortala(resim):
    """En fazla 20x20 olan resmi, kütle merkezi ortada olacak şekilde 28x28'e koyar.

    Kütle merkezi: piksellerin parlaklıklarına göre ağırlıklı ortalama
    konumu. Sınır kutusunun ortası yerine bunu kullanırız, çünkü MNIST de
    böyle hazırlanmış. Örneğin bir "7"nin ağırlığı üst çizgisine kayar.
    """
    boy, en = resim.shape
    satir, sutun = np.mgrid[0:boy, 0:en]
    toplam = resim.sum()
    merkez_satir = (satir * resim).sum() / toplam
    merkez_sutun = (sutun * resim).sum() / toplam

    # Resmin sol üst köşesini, kütle merkezi (14, 14)'e düşecek yere koy,
    # ama 28x28'in dışına taşmasına izin verme
    ust = int(np.clip(round(BOYUT / 2 - merkez_satir), 0, BOYUT - boy))
    sol = int(np.clip(round(BOYUT / 2 - merkez_sutun), 0, BOYUT - en))

    sonuc = np.zeros((BOYUT, BOYUT))
    sonuc[ust:ust + boy, sol:sol + en] = resim
    return sonuc


def mnist_bicimine_getir(tuval):
    """Çizim tuvalini (ör. 280x280, değerler 0-1) ağa verilecek (784,) diziye çevirir.

    Tuval boşsa None döner.
    """
    kirpik = kirp(tuval)
    if kirpik is None:
        return None

    # Uzun kenarı 20 yap, kısa kenarı aynı oranda küçült. Kısa kenar en az
    # 1 piksel kalsın, yoksa ince bir "1" tamamen kaybolurdu.
    boy, en = kirpik.shape
    oran = KUTU / max(boy, en)
    yeni_boy = max(1, round(boy * oran))
    yeni_en = max(1, round(en * oran))
    kucuk = olcekle(kirpik, yeni_boy, yeni_en)

    return np.clip(ortala(kucuk), 0.0, 1.0).reshape(BOYUT * BOYUT)
