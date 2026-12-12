"""Sıfırdan yazılmış küçük bir sinir ağı.

Yapı:  giriş (784) -> gizli katman (128, ReLU) -> çıkış (10, softmax)

NumPy'ı sadece dizi ve matris hesabı için kullanıyoruz. Ağın nasıl tahmin
yaptığı ve nasıl öğrendiği bu dosyada, adım adım yazılı.

Boyut gösterimi: N = aynı anda işlenen örnek (resim) sayısı.
"""
import numpy as np


def relu(z):
    """ReLU: negatifleri 0 yapar, pozitifleri olduğu gibi bırakır.

    Bu "eğrilik" olmasaydı, katmanları üst üste koymak tek bir büyük
    matris çarpımından farksız olurdu ve ağ sadece düz çizgiler
    öğrenebilirdi.
    """
    return np.maximum(0.0, z)


def softmax(z):
    """Her satırdaki puanları, toplamı 1 olan olasılıklara çevirir.

    Büyük puan büyük olasılık demektir. e^puan hesaplanıp satır toplamına
    bölünür.
    """
    # e^1000 bilgisayar için sonsuzdur (taşma). Her satırdan o satırın en
    # büyük değerini çıkarırsak sonuç değişmez (pay ve payda aynı sayıyla
    # çarpılmış olur), ama sayılar küçük kalır.
    kaydirilmis = z - z.max(axis=1, keepdims=True)
    us = np.exp(kaydirilmis)
    return us / us.sum(axis=1, keepdims=True)


def capraz_entropi(olasiliklar, y):
    """Ortalama kayıp: ağın DOĞRU cevaba verdiği olasılığın -log'u.

    Doğru cevaba 1'e yakın olasılık verdiyse kayıp 0'a yakın olur.
    0'a yakın olasılık verdiyse kayıp çok büyür. Ağın amacı bu sayıyı
    küçültmektir.
    """
    N = len(y)
    # Her satırdan, doğru etiketin sütunundaki olasılığı seç
    dogru_olasilik = olasiliklar[np.arange(N), y]
    # log(0) = -sonsuz olmasın diye çok küçük bir alt sınır koyuyoruz
    dogru_olasilik = np.clip(dogru_olasilik, 1e-12, 1.0)
    return float(-np.log(dogru_olasilik).mean())


class SinirAgi:
    def __init__(self, giris=784, gizli=128, cikis=10, tohum=0):
        rng = np.random.default_rng(tohum)

        # Ağırlıklar rastgele başlar. Hepsi aynı olsaydı, gizli katmandaki
        # her nöron aynı hesabı yapar ve aynı şeyi öğrenirdi.
        # Ölçek sqrt(2 / giriş sayısı) ("He başlatması"): ReLU'lu ağlarda
        # sinyalin katmandan katmana ne sönmesini ne de patlamasını sağlar.
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / giris), size=(giris, gizli))
        self.b1 = np.zeros(gizli)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / gizli), size=(gizli, cikis))
        self.b2 = np.zeros(cikis)

    def ileri(self, X):
        """İleri geçiş: resimlerden (N, 784) olasılıklara (N, 10).

        Ara sonuçları saklıyoruz, çünkü geri yayılım (öğrenme) bunlara
        ihtiyaç duyar.
        """
        # 1. Gizli katman: her nöron, 784 pikselin ağırlıklı toplamını alır
        #    (+ kendi bias'ı). X @ W1 bunu tüm nöronlar ve tüm resimler için
        #    tek seferde yapar.  (N, 784) @ (784, 128) -> (N, 128)
        z1 = X @ self.W1 + self.b1
        # 2. ReLU: negatif sonuçları sıfırla
        a1 = relu(z1)
        # 3. Çıkış katmanı: her rakam için bir puan.  (N, 128) @ (128, 10) -> (N, 10)
        z2 = a1 @ self.W2 + self.b2
        # 4. Puanları olasılığa çevir
        olasiliklar = softmax(z2)

        self._ara = {"X": X, "z1": z1, "a1": a1, "olasiliklar": olasiliklar}
        return olasiliklar

    def geri(self, y):
        """Geri yayılım: kaybın her ağırlığa göre türevini (gradyanını) bulur.

        Gradyan şu soruyu cevaplar: "Bu ağırlığı biraz artırırsam kayıp ne
        kadar artar?" Sonra ağırlıkları bunun tersi yönde, biraz hareket
        ettiririz. Hesap sondan başa doğru yapılır ve her adım zincir
        kuralıyla bir öncekine bağlanır. Bu yüzden adı "geri" yayılım.

        En son ileri() çağrısının ara sonuçlarını kullanır.
        """
        X = self._ara["X"]
        z1 = self._ara["z1"]
        a1 = self._ara["a1"]
        olasiliklar = self._ara["olasiliklar"]
        N = len(y)

        # Etiketleri "one-hot" yap: 3 -> [0,0,0,1,0,0,0,0,0,0]
        Y = np.zeros_like(olasiliklar)
        Y[np.arange(N), y] = 1.0

        # --- Çıkış katmanı ---
        # Softmax + çapraz entropinin z2'ye göre türevi çok sade çıkar:
        #   tahmin edilen olasılık - doğru cevap
        # Örnek: doğru rakam 3 ve ağ ona 0.7 verdiyse, o puanın hatası
        # -0.3'tür (puan artmalı). Yanlış rakamlara verilen olasılıklar da
        # pozitif hata olur (o puanlar azalmalı).
        # N'ye bölüyoruz, çünkü kayıp N örneğin ortalaması.
        dz2 = (olasiliklar - Y) / N                    # (N, 10)

        # z2 = a1 @ W2 + b2 olduğundan:
        # W2[i, j]'nin etkisi = a1'in i. değeri * z2'nin j. hatası (tüm örneklerin toplamı)
        dW2 = a1.T @ dz2                               # (128, N) @ (N, 10) -> (128, 10)
        db2 = dz2.sum(axis=0)                          # bias her örneğe aynen eklenir

        # --- Hatayı gizli katmana geri taşı ---
        # Her gizli nöron, bağlı olduğu çıkışlara W2 ağırlıklarıyla katkı
        # yapmıştı. Hatayı da aynı ağırlıklarla geri dağıtıyoruz.
        da1 = dz2 @ self.W2.T                          # (N, 10) @ (10, 128) -> (N, 128)

        # ReLU'nun türevi: girişi pozitifse 1 (sinyal geçer), değilse 0
        # (o nöron kapalıydı, sonuca etkisi yoktu, hata da geçmez).
        dz1 = da1 * (z1 > 0)                           # (N, 128)

        # --- Gizli katman ---
        # Çıkış katmanındakiyle aynı mantık: z1 = X @ W1 + b1
        dW1 = X.T @ dz1                                # (784, N) @ (N, 128) -> (784, 128)
        db1 = dz1.sum(axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def guncelle(self, gradyanlar, ogrenme_hizi):
        """Gradyan inişi: her ağırlığı, gradyanının ters yönünde biraz hareket ettir.

        Öğrenme hızı adımın büyüklüğüdür. Çok büyük olursa ağ hedefi
        ıskalar, çok küçük olursa öğrenme çok yavaş olur.
        """
        for ad, gradyan in gradyanlar.items():
            parametre = getattr(self, ad)
            parametre -= ogrenme_hizi * gradyan  # yerinde güncelle

    def kaydet(self, yol):
        """Öğrenilen ağırlıkları dosyaya yazar. Ağın bütün "bilgisi" bu 4 dizidedir."""
        np.savez(yol, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def yukle(cls, yol):
        """kaydet() ile yazılmış dosyadan bir ağ oluşturur."""
        with np.load(yol) as dosya:
            W1, b1, W2, b2 = dosya["W1"], dosya["b1"], dosya["W2"], dosya["b2"]
        # Katman boyutlarını ağırlıkların şeklinden okuyoruz
        ag = cls(giris=W1.shape[0], gizli=W1.shape[1], cikis=W2.shape[1])
        ag.W1, ag.b1, ag.W2, ag.b2 = W1, b1, W2, b2
        return ag

    def kayip(self, X, y):
        """X resimleri için ortalama çapraz entropi kaybı."""
        return capraz_entropi(self.ileri(X), y)

    def tahmin(self, X):
        """Her resim için en yüksek olasılıklı rakamı döner."""
        return self.ileri(X).argmax(axis=1)
