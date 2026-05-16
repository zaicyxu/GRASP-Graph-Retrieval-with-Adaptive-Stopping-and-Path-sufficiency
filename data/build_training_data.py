import os
import json
import random
from collections import defaultdict
from neo4j import GraphDatabase


class DataBuilder:
    def __init__(self):
        self.uri = "bolt://localhost:7687"
        self.user = "neo4j"
        self.password = "12345678"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_dir = os.path.join(base_dir, "..", "data")
        os.makedirs(self.output_dir, exist_ok=True)

        self.samples = 500000
        self.max_hop = 4
        self.neg_k = 6
        self.K = self.neg_k + 1 + 1  # pos + neg + STOP
        self.max_neighbors = 30
        self.num_parts = 4

        self.allowed_rel = {
            "Associate", "Cause", "Treat",
            "Inhibit", "Stimulate",
            "Positive_Correlate", "Negative_Correlate"
        }

        self.graph = defaultdict(list)
        self.nodes = []

    # -----------------------------
    def valid_node(self, x):
        if not x:
            return False
        if x.isdigit():
            return False
        if len(x) > 60:
            return False
        return True

    # -----------------------------
    def build_graph(self):
        print("[Graph] Building...")

        driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

        with driver.session() as session:
            result = session.run("""
                MATCH (h)-[r]->(t)
                RETURN h.name AS h, type(r) AS r, t.name AS t
            """)

            for i, record in enumerate(result):
                h, r, t = record["h"], record["r"], record["t"]

                if not self.valid_node(h) or not self.valid_node(t):
                    continue
                if r not in self.allowed_rel:
                    continue

                if len(self.graph[h]) < self.max_neighbors:
                    self.graph[h].append((r, t))

                if i % 50000 == 0:
                    print(f"[Graph] edges={i}")

        self.nodes = list(self.graph.keys())
        print(f"[Graph Done] nodes={len(self.nodes)}")

    # -----------------------------
    # 🔥 YOUR QUERY (UNCHANGED)
    # -----------------------------
    def build_query(self, h, t):
        vague = [
            f"I feel something is wrong after using {h}",
            f"After taking {h}, I don’t feel normal",
            f"{h} seems to be causing something weird",
            f"I think {h} triggered something in my body",
            f"My condition changed after I used {h}",
            f"I feel off and I think {h} might be related",
            f"{h} made me feel different somehow",
            f"I don’t know why but after {h}, things changed",
        ]

        semi = [
            f"Could {h} affect inflammation?",
            f"Is {h} related to immune response?",
            f"Can {h} influence biological processes?",
            f"Does {h} have downstream effects?",
            f"Is {h} linked to any disease?",
            f"Could {h} impact metabolic pathways?",
            f"Does {h} interact with cellular mechanisms?",
            f"Can {h} trigger systemic effects?",
        ]

        explicit = [
            f"Is {h} related to {t}?",
            f"Can {h} lead to {t}?",
            f"Is there a connection between {h} and {t}?",
            f"Could {h} eventually affect {t}?",
        ]

        clinical = [
            f"Does {h} have any association with pathological conditions?",
            f"Is {h} involved in disease mechanisms?",
            f"Could {h} contribute to downstream biological dysregulation?",
            f"Is there evidence linking {h} to systemic disorders?",
            f"Does {h} participate in regulatory pathways?",
        ]

        r = random.random()

        if r < 0.3:
            return random.choice(vague)
        elif r < 0.6:
            return random.choice(semi)
        elif r < 0.85:
            return random.choice(clinical)
        else:
            return random.choice(explicit)

    # -----------------------------
    def sample_path(self):
        for _ in range(5):
            cur = random.choice(self.nodes)
            visited = {cur}
            path = []

            hop = random.randint(1, self.max_hop)

            for _ in range(hop):
                neighbors = self.graph.get(cur)
                if not neighbors:
                    break

                r, nxt = random.choice(neighbors)

                if nxt in visited:
                    break

                path.append((cur, r, nxt))
                visited.add(nxt)
                cur = nxt

            if path:
                return path

        return None

    # -----------------------------
    # 🔥 FIXED: LOCAL ACTION SPACE ONLY
    # -----------------------------
    def build_actions(self, cur, correct_r, correct_next):
        neighbors = self.graph.get(cur, [])
        if not neighbors:
            return None

        pos = f"follow:{cur}|{correct_r}|{correct_next}"

        # collect local negatives ONLY
        neg = []
        for r, nxt in neighbors:
            a = f"follow:{cur}|{r}|{nxt}"
            if a != pos:
                neg.append(a)

        # if not enough neighbors, skip sample (very important)
        if len(neg) < self.neg_k:
            return None

        neg = random.sample(neg, self.neg_k)

        actions = [pos] + neg

        # 🔥 ONLY ONE STOP
        actions.append("STOP")

        random.shuffle(actions)

        return actions

    # -----------------------------
    def path_to_steps(self, path):
        h = path[0][0]
        t = path[-1][2]

        query = self.build_query(h, t)

        steps = []
        history = []

        for cur, r, nxt in path:
            history.append(cur)

            state = f"{query} [CUR] {cur} [PATH] " + " -> ".join(history)

            actions = self.build_actions(cur, r, nxt)
            if actions is None:
                return None

            correct = f"follow:{cur}|{r}|{nxt}"
            label = actions.index(correct)

            steps.append({
                "state": state,
                "actions": actions,
                "label": label
            })

        # final STOP step
        last = path[-1][2]
        history.append(last)

        state = f"{query} [CUR] {last} [PATH] " + " -> ".join(history)

        neighbors = self.graph.get(last, [])
        if len(neighbors) < self.neg_k:
            return None

        neg = [
            f"follow:{last}|{r}|{nxt}"
            for r, nxt in random.sample(neighbors, self.neg_k)
        ]

        actions = neg + ["STOP"]
        random.shuffle(actions)

        label = actions.index("STOP")

        steps.append({
            "state": state,
            "actions": actions,
            "label": label
        })

        return {"query": query, "steps": steps}

    # -----------------------------
    def generate(self):
        self.build_graph()
        print("[Data] Generating...")

        writers = [
            open(os.path.join(self.output_dir, f"multihop_part_{i}.jsonl"), "w", encoding="utf-8")
            for i in range(self.num_parts)
        ]

        valid = 0

        for i in range(self.samples):
            if i % 1000 == 0:
                print(f"[Loop] i={i}, valid={valid}")

            path = self.sample_path()
            if path is None:
                continue

            item = self.path_to_steps(path)
            if item is None:
                continue

            writers[i % self.num_parts].write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

            valid += 1

        for w in writers:
            w.close()

        print(f"[Done] valid={valid}")


if __name__ == "__main__":
    DataBuilder().generate()