"""Fareyle rakam çiz, eğittiğin ağ canlı olarak tahmin etsin.

Çalıştırma:  python cizim.py       (önce: python egit.py)

Sol tık: çiz.  Sağ tık ya da Delete: temizle.
"Bu rakam" düğmeleri: çizimi kaydeder ve ağa o anda öğretir.
"Geri al": yanlış düğmeye bastıysan son öğrenmeyi ve kaydı geri alır.

Kişisel ağı tamamen sıfırlamak istersen pencereyi kapatıp proje klasöründeki
agirliklar-kisisel.npz (kişisel ağ) ve kisisel_veri.npz (çizimlerin)
dosyalarını sil. Orijinal ağ (agirliklar.npz) hiç değişmez.
"""
import os
import sys

import numpy as np

import kisisel
from onisleme import mnist_bicimine_getir
from veri import AGIRLIK_YOLU, KISISEL_AGIRLIK_YOLU, KISISEL_VERI_YOLU

TUVAL_BOYU = 280      # çizim alanı (28x28'in 10 katı)
# Fırça kalınlığı sabit, ama ön işleme çizimi 20 piksele ölçekler. Bu yüzden
# çizgi kalınlığı çizimin boyuna göre değişir: tuvali büyük kullanan
# (yaklaşık 150-250 piksel boyunda) bir rakamda MNIST kalınlığına yakın
# kalır. Küçük bir rakamda ise çizgi, rakama oranla çok kalın olur. Rakam
# bir lekeye döner ve ağ yanılır.
FIRCA_YARICAPI = 10
IPUCU = "Rakamı büyük çiz (alanı doldur)\nSol tık: çiz  ·  Sağ tık / Delete: temizle"
ONIZLEME_KATI = 5     # "ağın gördüğü" resim 28x28 -> 140x140 gösterilir


def firca(tuval, x, y, yaricap):
    """(x, y) merkezli dolu bir daireyi tuvale 1.0 olarak boyar.

    x sütun (yatay), y satır (dikey). Ekran koordinatları böyledir.
    """
    boy, en = tuval.shape
    # Sadece dairenin içine düşebilecek kareye bak, tuvalin dışına taşma
    y0, y1 = max(0, int(y - yaricap)), min(boy, int(y + yaricap) + 1)
    x0, x1 = max(0, int(x - yaricap)), min(en, int(x + yaricap) + 1)
    if y0 >= y1 or x0 >= x1:
        return  # daire tamamen tuvalin dışında
    satir, sutun = np.mgrid[y0:y1, x0:x1]
    icinde = (satir - y) ** 2 + (sutun - x) ** 2 <= yaricap ** 2
    tuval[y0:y1, x0:x1][icinde] = 1.0


def firca_cizgi(tuval, x0, y0, x1, y1, yaricap):
    """İki nokta arasına kesintisiz kalın bir çizgi çizer.

    Fare hızlı hareket edince iki olay arasında büyük boşluk kalır. Aradaki
    noktalara da fırça basarak boşluğu dolduruyoruz.
    """
    uzunluk = np.hypot(x1 - x0, y1 - y0)
    adim_sayisi = max(1, int(np.ceil(uzunluk / (yaricap / 2))))
    for t in np.linspace(0.0, 1.0, adim_sayisi + 1):
        firca(tuval, x0 + t * (x1 - x0), y0 + t * (y1 - y0), yaricap)


def tahmin_et(ag, tuval):
    """(olasılıklar (10,), ağın gördüğü 28x28 resim) döner. Tuval boşsa None."""
    girdi = mnist_bicimine_getir(tuval)
    if girdi is None:
        return None
    olasiliklar = ag.ileri(girdi.reshape(1, 784))[0]
    return olasiliklar, girdi.reshape(28, 28)


class CizimPenceresi:
    CUBUK_ENI = 160

    def __init__(self, kok, ag, kisisel_mi=False, X_mnist=None, y_mnist=None,
                 kayit_yolu=KISISEL_VERI_YOLU, agirlik_yolu=KISISEL_AGIRLIK_YOLU):
        import tkinter as tk

        self.kok = kok
        self.ag = ag
        self.kisisel_mi = kisisel_mi
        # Canlı öğrenmede unutmayı önlemek için karıştırılacak MNIST örnekleri
        self.X_mnist, self.y_mnist = X_mnist, y_mnist
        self.kayit_yolu = kayit_yolu
        self.agirlik_yolu = agirlik_yolu
        self.X_kisisel, self.y_kisisel = kisisel.ornekleri_yukle(kayit_yolu)
        self.kaydedildi = False       # ekrandaki çizim zaten etiketlendi mi?
        self.geri_alinacak = None     # son öğrenmeden önceki durum
        self.tuval_dizisi = np.zeros((TUVAL_BOYU, TUVAL_BOYU))
        self.son_nokta = None
        self.bekleyen_guncelleme = None

        kok.title("Rakam Çiz: ağın tahmini")
        kok.configure(bg="#1e1e1e")
        kok.resizable(False, False)

        # --- Sol: çizim alanı ---
        sol = tk.Frame(kok, bg="#1e1e1e")
        sol.grid(row=0, column=0, padx=12, pady=12, sticky="n")
        self.tuval = tk.Canvas(sol, width=TUVAL_BOYU, height=TUVAL_BOYU, bg="black",
                               highlightthickness=1, highlightbackground="#555", cursor="pencil")
        self.tuval.pack()
        tk.Button(sol, text="Temizle", command=self.temizle).pack(fill="x", pady=(8, 0))
        tk.Label(sol, text=IPUCU,
                 fg="#aaa", bg="#1e1e1e").pack(pady=(4, 0))

        # --- "Bu rakam" düğmeleri: canlı öğrenme ---
        tk.Label(sol, text="Bu rakam (kaydet ve öğret):", fg="white",
                 bg="#1e1e1e").pack(anchor="w", pady=(10, 2))
        dugmeler = tk.Frame(sol, bg="#1e1e1e")
        dugmeler.pack()
        for rakam in range(10):
            # rakam=rakam: her düğme kendi rakamını hatırlasın (yoksa hepsi 9 olurdu)
            tk.Button(dugmeler, text=str(rakam), width=4, font=("Consolas", 11, "bold"),
                      command=lambda rakam=rakam: self.etiketle(rakam)
                      ).grid(row=rakam // 5, column=rakam % 5, padx=2, pady=2)
        tk.Button(sol, text="Geri al (son öğrenme)", command=self.geri_al
                  ).pack(fill="x", pady=(4, 0))
        self.ogrenme_yazisi = tk.Label(sol, text="", fg="#7ed321", bg="#1e1e1e",
                                       font=("Consolas", 12, "bold"))
        self.ogrenme_yazisi.pack(pady=(6, 0))
        self.ag_yazisi = tk.Label(sol, text="", fg="#aaa", bg="#1e1e1e")
        self.ag_yazisi.pack()
        self.ag_yazisini_guncelle()

        # --- Sağ: olasılık çubukları ve önizleme ---
        sag = tk.Frame(kok, bg="#1e1e1e")
        sag.grid(row=0, column=1, padx=(0, 12), pady=12, sticky="n")
        self.tahmin_yazisi = tk.Label(sag, text="Bir rakam çiz", font=("Segoe UI", 16, "bold"),
                                      fg="white", bg="#1e1e1e")
        self.tahmin_yazisi.pack(anchor="w")

        self.cubuklar = tk.Canvas(sag, width=40 + self.CUBUK_ENI + 60, height=10 * 22,
                                  bg="#1e1e1e", highlightthickness=0)
        self.cubuklar.pack(pady=(6, 10))
        self.cubuk_ogeleri = []
        for rakam in range(10):
            y = rakam * 22
            self.cubuklar.create_text(12, y + 10, text=str(rakam), fill="white",
                                      font=("Consolas", 12))
            cubuk = self.cubuklar.create_rectangle(30, y + 3, 30, y + 17, fill="#4a90d9", width=0)
            yazi = self.cubuklar.create_text(40 + self.CUBUK_ENI, y + 10, text="", anchor="w",
                                             fill="#ccc", font=("Consolas", 10))
            self.cubuk_ogeleri.append((cubuk, yazi))

        tk.Label(sag, text="Ağın gördüğü (28×28):", fg="#aaa", bg="#1e1e1e").pack(anchor="w")
        boy = 28 * ONIZLEME_KATI
        self.onizleme = tk.Canvas(sag, width=boy, height=boy, bg="black",
                                  highlightthickness=1, highlightbackground="#555")
        self.onizleme.pack(anchor="w", pady=(4, 0))
        # Her piksel için bir kare. Renklerini her güncellemede değiştireceğiz.
        self.onizleme_kareleri = [
            [self.onizleme.create_rectangle(s * ONIZLEME_KATI, r * ONIZLEME_KATI,
                                            (s + 1) * ONIZLEME_KATI, (r + 1) * ONIZLEME_KATI,
                                            fill="black", width=0)
             for s in range(28)]
            for r in range(28)
        ]

        # --- Fare ve klavye olayları ---
        self.tuval.bind("<ButtonPress-1>", self.basildi)
        self.tuval.bind("<B1-Motion>", self.surukleniyor)
        self.tuval.bind("<ButtonRelease-1>", self.birakildi)
        self.tuval.bind("<Button-3>", lambda olay: self.temizle())
        kok.bind("<Delete>", lambda olay: self.temizle())

    def basildi(self, olay):
        self.son_nokta = (olay.x, olay.y)
        self.ciz(olay.x, olay.y)

    def surukleniyor(self, olay):
        self.ciz(olay.x, olay.y)
        # Her fare hareketinde değil, en fazla 50 ms'de bir tahmin et
        if self.bekleyen_guncelleme is None:
            self.bekleyen_guncelleme = self.kok.after(50, self.guncelle)

    def birakildi(self, olay):
        self.son_nokta = None
        self.guncelle()

    def ciz(self, x, y):
        x0, y0 = self.son_nokta or (x, y)
        r = FIRCA_YARICAPI
        # Ekranda: yuvarlak uçlu kalın çizgi
        self.tuval.create_line(x0, y0, x, y, width=2 * r, fill="white",
                               capstyle="round", joinstyle="round")
        self.tuval.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="")
        # Dizide: aynı çizgi. Ağ ekrandaki resmi değil, bu diziyi görür.
        firca_cizgi(self.tuval_dizisi, x0, y0, x, y, r)
        self.son_nokta = (x, y)
        self.kaydedildi = False  # çizim değişti, yeniden etiketlenebilir

    def guncelle(self):
        if self.bekleyen_guncelleme is not None:
            self.kok.after_cancel(self.bekleyen_guncelleme)
            self.bekleyen_guncelleme = None

        sonuc = tahmin_et(self.ag, self.tuval_dizisi)
        if sonuc is None:
            olasiliklar, onizleme = np.zeros(10), np.zeros((28, 28))
            self.tahmin_yazisi.config(text="Bir rakam çiz")
        else:
            olasiliklar, onizleme = sonuc
            en_iyi = int(olasiliklar.argmax())
            self.tahmin_yazisi.config(
                text=f"Tahmin: {en_iyi}  (%{100 * olasiliklar[en_iyi]:.0f})")

        en_iyi = int(olasiliklar.argmax()) if sonuc is not None else -1
        for rakam, (cubuk, yazi) in enumerate(self.cubuk_ogeleri):
            p = float(olasiliklar[rakam])
            y = rakam * 22
            self.cubuklar.coords(cubuk, 30, y + 3, 30 + p * self.CUBUK_ENI, y + 17)
            self.cubuklar.itemconfig(cubuk, fill="#f5a623" if rakam == en_iyi else "#4a90d9")
            self.cubuklar.itemconfig(yazi, text=f"%{100 * p:.1f}" if sonuc is not None else "")

        for r in range(28):
            for s in range(28):
                gri = int(round(255 * onizleme[r, s]))
                self.onizleme.itemconfig(self.onizleme_kareleri[r][s],
                                         fill=f"#{gri:02x}{gri:02x}{gri:02x}")

    def ag_yazisini_guncelle(self):
        if self.kisisel_mi:
            metin = f"Ağ: kişisel ({len(self.y_kisisel)} çizim)"
        else:
            metin = "Ağ: orijinal (sadece MNIST)"
        self.ag_yazisi.config(text=metin)

    def etiketle(self, rakam):
        """'Bu çizim aslında `rakam`': kaydet, ağa öğret, sonucu göster."""
        girdi = mnist_bicimine_getir(self.tuval_dizisi)
        if girdi is None:
            self.ogrenme_yazisi.config(text="Önce bir rakam çiz", fg="#f5a623")
            return None
        if self.kaydedildi:
            # Aynı çizimi iki kez kaydetmek ölçümü bozar (olc.py) ve ağa aynı
            # şeyi fazladan ezberletir.
            self.ogrenme_yazisi.config(text="Bu çizim zaten kaydedildi.\nYeni bir rakam çiz.",
                                       fg="#f5a623")
            return None

        # 0. Geri alabilmek için şimdiki durumu hatırla
        self.geri_alinacak = {
            "agirliklar": {ad: getattr(self.ag, ad).copy() for ad in ["W1", "b1", "W2", "b2"]},
            "kisisel_mi": self.kisisel_mi,
            "dosya_vardi": os.path.exists(self.agirlik_yolu),
        }

        # 1. Çizimi kaydet (ölçüm ve sonraki öğrenmeler için)
        kisisel.ornek_ekle(girdi, rakam, self.kayit_yolu)

        # 2. Öğret: birkaç adım ileri -> geri -> guncelle
        once, sonra = kisisel.canli_ogren(self.ag, girdi, rakam, self.X_kisisel, self.y_kisisel,
                                          self.X_mnist, self.y_mnist)

        # 3. Yeni çizimi de hafızaya ekle ve kişisel ağı kaydet.
        #    Orijinal agirliklar.npz'ye dokunulmaz.
        self.X_kisisel = np.vstack([self.X_kisisel, girdi.reshape(1, 784)])
        self.y_kisisel = np.append(self.y_kisisel, rakam)
        kisisel.atomik_kaydet(self.ag, self.agirlik_yolu)
        self.kisisel_mi = True
        self.kaydedildi = True

        metin = f"{rakam}: %{100 * once:.0f} → %{100 * sonra:.0f}"
        self.ogrenme_yazisi.config(text=metin, fg="#7ed321")
        self.ag_yazisini_guncelle()
        self.guncelle()  # çubuklar yeni ağın tahminini göstersin
        return metin

    def geri_al(self):
        """Son 'Bu rakam' basışını tamamen geri alır: ağ, kayıt ve ekran."""
        if self.geri_alinacak is None:
            self.ogrenme_yazisi.config(text="Geri alınacak bir şey yok", fg="#f5a623")
            return None
        once = self.geri_alinacak
        self.geri_alinacak = None  # sadece bir adım geri alınabilir

        # Ağırlıkları öğrenmeden önceki haline döndür
        for ad, deger in once["agirliklar"].items():
            setattr(self.ag, ad, deger)
        if once["dosya_vardi"]:
            kisisel.atomik_kaydet(self.ag, self.agirlik_yolu)
        elif os.path.exists(self.agirlik_yolu):
            os.remove(self.agirlik_yolu)  # öncesinde kişisel ağ yoktu
        self.kisisel_mi = once["kisisel_mi"]

        # Son kaydı sil
        kisisel.son_ornegi_sil(self.kayit_yolu)
        self.X_kisisel, self.y_kisisel = self.X_kisisel[:-1], self.y_kisisel[:-1]

        self.kaydedildi = False  # aynı çizim için doğru düğmeye basılabilsin
        self.ogrenme_yazisi.config(text="Geri alındı. Doğru rakama bas.", fg="#7ed321")
        self.ag_yazisini_guncelle()
        self.guncelle()
        return "Geri alındı"

    def temizle(self):
        self.tuval.delete("all")
        self.tuval_dizisi[:] = 0.0
        self.son_nokta = None
        self.kaydedildi = False
        self.guncelle()


def main(agirlik_yolu=AGIRLIK_YOLU):
    if not os.path.exists(agirlik_yolu):
        print("Önce eğitim gerekli: python egit.py")
        return 1

    import tkinter as tk

    import veri

    try:
        # Canlı öğrenmede karıştırmak için MNIST eğitim seti
        (X_mnist, y_mnist), _ = veri.mnist_yukle()
    except RuntimeError as hata:
        print(hata)
        return 1
    ag, kisisel_mi = kisisel.ag_yukle()

    kok = tk.Tk()
    CizimPenceresi(kok, ag, kisisel_mi=kisisel_mi, X_mnist=X_mnist, y_mnist=y_mnist)
    kok.mainloop()
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
