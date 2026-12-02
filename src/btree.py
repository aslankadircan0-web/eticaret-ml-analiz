import csv
import time


def tr_lower(text):
    """Türkçe karakter uyumlu küçük harf dönüşümü (İ -> i, I -> ı)."""
    return str(text).replace("İ", "i").replace("I", "ı").lower().strip()


class BTreeNode:
    def __init__(self, t, leaf=False):
        self.t = t              # Minimum derece (Minimum degree)
        self.leaf = leaf        # Yaprak düğüm mü? (True/False)
        self.keys = []          # Eleman formatı: [anahtar, [urun_sozlukleri...]]
        self.children = []      # Alt düğüm (BTreeNode) referansları


class BTree:
    def __init__(self, t=16):
        """
        t: Minimum derece. Bir düğüm en az (t-1), en fazla (2t-1) anahtar tutar.
        Anahtar tekil float (price) veya bileşik tuple (sub_category, price) olabilir.
        """
        self.t = t
        self.root = BTreeNode(t, leaf=True)
        self.split_count = 0        # Ekleme sırasındaki toplam düğüm bölünmesi
        self.visited_nodes = 0      # Sorguda ziyaret edilen düğüm sayısı

    def _find_key_index(self, keys, key):
        """Düğüm içindeki sıralı anahtarlarda ikili arama (Binary Search) yapar."""
        low = 0
        high = len(keys) - 1
        while low <= high:
            mid = (low + high) // 2
            if keys[mid][0] == key:
                return mid, True
            elif keys[mid][0] < key:
                low = mid + 1
            else:
                high = mid - 1
        return low, False

    def _append_if_exists(self, node, key, product):
        """Anahtar ağaçta zaten mevcutsa yeni düğüm/anahtar açmadan listeye ekler."""
        idx, found = self._find_key_index(node.keys, key)
        if found:
            node.keys[idx][1].append(product)
            return True
        if node.leaf:
            return False
        return self._append_if_exists(node.children[idx], key, product)

    def insert(self, key, product):
        """Ağaca yeni bir ürün kaydı ekler."""
        if self._append_if_exists(self.root, key, product):
            return

        root = self.root
        if len(root.keys) == (2 * self.t) - 1:
            new_root = BTreeNode(self.t, leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key, product)
        else:
            self._insert_non_full(root, key, product)

    def _split_child(self, parent, index):
        """Dolu olan child düğümünü ortadan ikiye böler ve ortanca anahtarı yukarı taşır."""
        self.split_count += 1
        t = self.t
        full_child = parent.children[index]
        new_child = BTreeNode(t, leaf=full_child.leaf)

        median_item = full_child.keys[t - 1]
        new_child.keys = full_child.keys[t:]
        full_child.keys = full_child.keys[:t - 1]

        if not full_child.leaf:
            new_child.children = full_child.children[t:]
            full_child.children = full_child.children[:t]

        parent.children.insert(index + 1, new_child)
        parent.keys.insert(index, median_item)

    def _insert_non_full(self, node, key, product):
        """Dolu olmayan bir düğüme yeni anahtarı yerleştirir."""
        idx, _ = self._find_key_index(node.keys, key)

        if node.leaf:
            node.keys.insert(idx, [key, [product]])
        else:
            if len(node.children[idx].keys) == (2 * self.t) - 1:
                self._split_child(node, idx)
                if key > node.keys[idx][0]:
                    idx += 1
            self._insert_non_full(node.children[idx], key, product)

    @staticmethod
    def _matches_filters(product, cat_norm, sub_cat_norm):
        """Opsiyonel kategori ve alt kategori filtrelerini kontrol eder."""
        if cat_norm and cat_norm not in tr_lower(product.get("category", "")):
            return False
        if sub_cat_norm and sub_cat_norm not in tr_lower(product.get("sub_category", "")):
            return False
        return True

    def search_range(self, min_key, max_key, category=None, sub_category=None):
        """
        [min_key, max_key] aralığındaki ürünleri sıralı olarak döndürür.
        İsteğe bağlı olarak category ve sub_category filtresi uygulanabilir.
        """
        self.visited_nodes = 0
        results = []
        cat_norm = tr_lower(category) if category else None
        sub_cat_norm = tr_lower(sub_category) if sub_category else None
        self._search_range_node(self.root, min_key, max_key, results, cat_norm, sub_cat_norm)
        return results

    def _search_range_node(self, node, min_key, max_key, results, cat_norm, sub_cat_norm):
        """In-order mantığıyla yalnızca aralıkla kesişen alt ağaçlara iner."""
        self.visited_nodes += 1
        i = 0
        n = len(node.keys)

        while i < n and node.keys[i][0] < min_key:
            i += 1

        while i < n and node.keys[i][0] <= max_key:
            if not node.leaf:
                self._search_range_node(node.children[i], min_key, max_key, results, cat_norm, sub_cat_norm)
            if cat_norm is None and sub_cat_norm is None:
                results.extend(node.keys[i][1])
            else:
                for p in node.keys[i][1]:
                    if self._matches_filters(p, cat_norm, sub_cat_norm):
                        results.append(p)
            i += 1

        if not node.leaf and i <= n:
            self._search_range_node(node.children[i], min_key, max_key, results, cat_norm, sub_cat_norm)

    def get_height(self):
        """Ağacın mevcut yüksekliğini hesaplar."""
        height = 1
        curr = self.root
        while not curr.leaf:
            height += 1
            curr = curr.children[0]
        return height


# --- DOĞRULAMA VE TEST BLOĞU ---
if __name__ == "__main__":
    csv_path = "data/processed/mock_clean_products.csv"
    products = []

    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row["price"] = float(row["price"])
            row["rating"] = float(row["rating"])
            row["review_count"] = int(row["review_count"])
            row["quality_score"] = float(row["quality_score"])
            row["sub_category"] = row.get("sub_category", "").strip()
            products.append(row)

    # 1. Tekil Fiyat İndeksi
    btree_price = BTree(t=16)
    for item in products:
        btree_price.insert(item["price"], item)

    # 2. Bileşik İndeks: (sub_category, price)
    btree_subcat = BTree(t=16)
    for item in products:
        btree_subcat.insert((tr_lower(item["sub_category"]), item["price"]), item)

    sub_target = "Robot Süpürgeler"
    min_p, max_p = 500.0, 1500.0

    t0 = time.perf_counter()
    res_comp = btree_subcat.search_range((tr_lower(sub_target), min_p), (tr_lower(sub_target), max_p))
    t_comp = (time.perf_counter() - t0) * 1000

    expected = [p for p in products if min_p <= p["price"] <= max_p and tr_lower(p["sub_category"]) == tr_lower(sub_target)]
    assert len(res_comp) == len(expected), "HATA: Bileşik B-Tree sonucu uyuşmuyor!"

    print(f"B-Tree Bileşik İndeks -> Yükseklik: {btree_subcat.get_height()} | Split: {btree_subcat.split_count}")
    print(f"Sorgu [{sub_target}, {min_p}-{max_p} TL]: {len(res_comp)} ürün | {btree_subcat.visited_nodes} düğüm | {t_comp:.3f} ms (Doğrulama Başarılı)")