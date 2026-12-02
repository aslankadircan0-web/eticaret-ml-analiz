import csv
import time


def tr_lower(text):
    """Türkçe karakter uyumlu küçük harf dönüşümü (İ -> i, I -> ı)."""
    return str(text).replace("İ", "i").replace("I", "ı").lower().strip()


class BPlusTreeNode:
    def __init__(self, order, leaf=False):
        self.order = order          # Maksimum çocuk sayısı (M)
        self.leaf = leaf            # Yaprak düğüm mü? (True/False)
        self.keys = []              # Yaprakta: [anahtar, [urunler...]] | İç düğümde: anahtar
        self.children = []          # Alt düğüm referansları (sadece iç düğümlerde)
        self.next = None            # Sonraki yaprak düğüm işaretçisi (Linked Leaf)


class BPlusTree:
    def __init__(self, order=32):
        """
        order (M): Düğüm derecesi. Bir düğüm en fazla (order - 1) anahtar tutar.
        Anahtar tekil float (price) veya bileşik tuple (sub_category, price) olabilir.
        """
        self.order = order
        self.root = BPlusTreeNode(order, leaf=True)
        self.split_count = 0        # Ekleme sırasındaki toplam düğüm bölünmesi
        self.visited_nodes = 0      # Sorguda ziyaret edilen düğüm sayısı

    def _find_leaf_with_path(self, key):
        """Anahtarın ait olduğu yaprağı bulur ve izlenen üst düğüm yolunu (path) döndürür."""
        path = []
        curr = self.root
        while not curr.leaf:
            self.visited_nodes += 1
            low, high = 0, len(curr.keys) - 1
            idx = len(curr.keys)
            while low <= high:
                mid = (low + high) // 2
                if key < curr.keys[mid]:
                    idx = mid
                    high = mid - 1
                else:
                    low = mid + 1
            path.append((curr, idx))
            curr = curr.children[idx]
        return curr, path

    def _find_in_leaf(self, leaf, key):
        """Yaprak düğüm içinde ikili arama (Binary Search) yapar."""
        low, high = 0, len(leaf.keys) - 1
        while low <= high:
            mid = (low + high) // 2
            if leaf.keys[mid][0] == key:
                return mid, True
            elif leaf.keys[mid][0] < key:
                low = mid + 1
            else:
                high = mid - 1
        return low, False

    def insert(self, key, product):
        """Ağaca yeni bir ürün kaydı ekler."""
        saved_visited = self.visited_nodes
        leaf, path = self._find_leaf_with_path(key)
        self.visited_nodes = saved_visited

        idx, found = self._find_in_leaf(leaf, key)
        if found:
            leaf.keys[idx][1].append(product)
            return

        leaf.keys.insert(idx, [key, [product]])

        if len(leaf.keys) == self.order:
            self._split_leaf(leaf, path)

    def _split_leaf(self, leaf, path):
        """Dolu yaprak düğümünü ikiye böler, sağ yaprağı bağlar ve ilk anahtarını yukarı kopyalar."""
        self.split_count += 1
        mid = len(leaf.keys) // 2

        new_leaf = BPlusTreeNode(self.order, leaf=True)
        new_leaf.keys = leaf.keys[mid:]
        leaf.keys = leaf.keys[:mid]

        new_leaf.next = leaf.next
        leaf.next = new_leaf

        promote_key = new_leaf.keys[0][0]
        self._insert_into_parent(leaf, promote_key, new_leaf, path)

    def _insert_into_parent(self, left_node, promote_key, right_node, path):
        """Bölünmeden gelen anahtarı üst düğüme ekler; üst düğüm de dolarsa zincirleme böler."""
        if not path:
            new_root = BPlusTreeNode(self.order, leaf=False)
            new_root.keys = [promote_key]
            new_root.children = [left_node, right_node]
            self.root = new_root
            return

        parent, insert_idx = path.pop()
        parent.keys.insert(insert_idx, promote_key)
        parent.children.insert(insert_idx + 1, right_node)

        if len(parent.keys) == self.order:
            self.split_count += 1
            mid = len(parent.keys) // 2
            push_up_key = parent.keys[mid]

            new_internal = BPlusTreeNode(self.order, leaf=False)
            new_internal.keys = parent.keys[mid + 1:]
            parent.keys = parent.keys[:mid]

            new_internal.children = parent.children[mid + 1:]
            parent.children = parent.children[:mid + 1]

            self._insert_into_parent(parent, push_up_key, new_internal, path)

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
        [min_key, max_key] aralığındaki ürünleri getirir.
        Kökten yalnızca min_key yaprağına iner, sonrası yaprak bağlantılarıyla (next) yatay taranır.
        """
        self.visited_nodes = 0
        results = []
        cat_norm = tr_lower(category) if category else None
        sub_cat_norm = tr_lower(sub_category) if sub_category else None

        leaf, _ = self._find_leaf_with_path(min_key)

        while leaf is not None:
            self.visited_nodes += 1
            for key, product_list in leaf.keys:
                if key < min_key:
                    continue
                if key > max_key:
                    return results
                if cat_norm is None and sub_cat_norm is None:
                    results.extend(product_list)
                else:
                    for p in product_list:
                        if self._matches_filters(p, cat_norm, sub_cat_norm):
                            results.append(p)
            leaf = leaf.next

        return results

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

    bplus_subcat = BPlusTree(order=32)
    for item in products:
        bplus_subcat.insert((tr_lower(item["sub_category"]), item["price"]), item)

    sub_target = "Robot Süpürgeler"
    min_p, max_p = 500.0, 1500.0

    t0 = time.perf_counter()
    res_comp = bplus_subcat.search_range((tr_lower(sub_target), min_p), (tr_lower(sub_target), max_p))
    t_comp = (time.perf_counter() - t0) * 1000

    expected = [p for p in products if min_p <= p["price"] <= max_p and tr_lower(p["sub_category"]) == tr_lower(sub_target)]
    assert len(res_comp) == len(expected), "HATA: Bileşik B+ Tree sonucu uyuşmuyor!"

#kdsafjladfald
    print(f"B+ Tree Bileşik İndeks -> Yükseklik: {bplus_subcat.get_height()} | Split: {bplus_subcat.split_count}")
    print(f"Sorgu [{sub_target}, {min_p}-{max_p} TL]: {len(res_comp)} ürün | {bplus_subcat.visited_nodes} düğüm | {t_comp:.3f} ms (Doğrulama Başarılı)")