import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Cora Node Classification", layout="wide", page_icon="📊")

# ─── Title ───
st.title("📊 Node Classification on Cora Dataset")
st.markdown("**EE-985 — Graphical Methods for Autonomous Systems** | Assignment #02")
st.markdown("---")

# ─── Sidebar Controls ───
st.sidebar.header("⚙️ Parameters")
test_size = st.sidebar.slider("Test split ratio", 0.1, 0.5, 0.3, 0.05)
random_seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
max_iter = st.sidebar.slider("ICA max iterations", 1, 30, 10)
subgraph_size = st.sidebar.slider("Subgraph nodes (visualization)", 30, 300, 100, 10)

st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Run Classification", type="primary", use_container_width=True)


# ─── Cache data loading ───
@st.cache_data
def load_cora():
    content = pd.read_csv('cora/cora.content', sep='\t', header=None)
    paper_ids = content.iloc[:, 0].values
    features = content.iloc[:, 1:-1].values.astype(np.float32)
    labels_raw = content.iloc[:, -1].values

    le = LabelEncoder()
    labels = le.fit_transform(labels_raw)
    class_names = le.classes_
    num_classes = len(class_names)

    id_to_idx = {pid: idx for idx, pid in enumerate(paper_ids)}

    cites = pd.read_csv('cora/cora.cites', sep='\t', header=None, names=['cited', 'citing'])

    G = nx.Graph()
    for idx, pid in enumerate(paper_ids):
        G.add_node(idx, paper_id=pid, label=labels[idx])

    for _, row in cites.iterrows():
        src = id_to_idx.get(row['cited'])
        dst = id_to_idx.get(row['citing'])
        if src is not None and dst is not None:
            G.add_edge(src, dst)

    return G, features, labels, class_names, num_classes, paper_ids


# ─── Classifiers ───
def relational_classifier(G, test_idx, known_labels, num_classes):
    all_train_labels = list(known_labels.values())
    most_common_train_label = Counter(all_train_labels).most_common(1)[0][0]
    predictions = {}
    no_neighbor_count = 0
    for node in test_idx:
        neighbors = list(G.neighbors(node))
        neighbor_labels = [known_labels[n] for n in neighbors if n in known_labels]
        if len(neighbor_labels) > 0:
            label_counts = Counter(neighbor_labels)
            predictions[node] = label_counts.most_common(1)[0][0]
        else:
            predictions[node] = most_common_train_label
            no_neighbor_count += 1
    return predictions, no_neighbor_count


def compute_neighbor_summary(G, node, current_labels, num_classes):
    neighbors = list(G.neighbors(node))
    z = np.zeros(num_classes, dtype=np.float32)
    for n in neighbors:
        if n in current_labels:
            z[current_labels[n]] += 1
    total = z.sum()
    if total > 0:
        z /= total
    return z


def iterative_classification(G, features, labels, train_idx, test_idx, num_classes, max_iter=10):
    X_train = features[train_idx]
    y_train = labels[train_idx]

    phi_0 = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs', multi_class='multinomial')
    phi_0.fit(X_train, y_train)

    current_labels = {idx: labels[idx] for idx in train_idx}

    Z_train = np.array([
        compute_neighbor_summary(G, node, current_labels, num_classes)
        for node in train_idx
    ])

    X_train_combined = np.hstack([X_train, Z_train])
    phi_r = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs', multi_class='multinomial')
    phi_r.fit(X_train_combined, y_train)

    X_test = features[test_idx]
    test_predictions = phi_0.predict(X_test)

    for i, node in enumerate(test_idx):
        current_labels[node] = test_predictions[i]

    init_acc = accuracy_score(labels[test_idx], test_predictions)
    history = [{"Iteration": "Init", "Changed": "-", "Accuracy": f"{init_acc:.4f}"}]

    for iteration in range(1, max_iter + 1):
        Z_test = np.array([
            compute_neighbor_summary(G, node, current_labels, num_classes)
            for node in test_idx
        ])
        X_test_combined = np.hstack([X_test, Z_test])
        new_predictions = phi_r.predict(X_test_combined)
        changed = int(np.sum(new_predictions != test_predictions))
        test_predictions = new_predictions
        for i, node in enumerate(test_idx):
            current_labels[node] = test_predictions[i]
        acc = accuracy_score(labels[test_idx], test_predictions)
        history.append({"Iteration": str(iteration), "Changed": str(changed), "Accuracy": f"{acc:.4f}"})
        if changed == 0:
            break

    return test_predictions, history


# ─── Load Data ───
G, features, labels, class_names, num_classes, paper_ids = load_cora()

# ─── Task 1: Dataset Stats ───
st.header("📁 Task 1: Cora Dataset")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Nodes (papers)", G.number_of_nodes())
col2.metric("Edges (citations)", G.number_of_edges())
col3.metric("Features", features.shape[1])
col4.metric("Classes", num_classes)

label_dist = pd.DataFrame({
    "Class": class_names,
    "Count": [int(np.sum(labels == i)) for i in range(num_classes)],
    "Percentage": [f"{np.sum(labels == i)/len(labels)*100:.1f}%" for i in range(num_classes)]
})
fig_dist = px.bar(label_dist, x="Class", y="Count", color="Class",
                  title="Label Distribution", text="Count")
fig_dist.update_layout(showlegend=False)
st.plotly_chart(fig_dist, use_container_width=True)

# ─── Run when button is clicked or on first load ───
if run_button or "results_ready" not in st.session_state:
    np.random.seed(random_seed)

    # ─── Task 2: Train-Test Split ───
    all_indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        all_indices, test_size=test_size, random_state=random_seed, stratify=labels
    )
    known_labels = {idx: labels[idx] for idx in train_idx}

    # ─── Task 3: Relational Classifier ───
    rc_predictions, rc_no_neighbors = relational_classifier(G, test_idx, known_labels, num_classes)
    rc_pred_labels = np.array([rc_predictions[node] for node in test_idx])
    rc_true_labels = labels[test_idx]
    rc_accuracy = accuracy_score(rc_true_labels, rc_pred_labels)

    # ─── Task 4: ICA ───
    ica_pred_labels, ica_history = iterative_classification(
        G, features, labels, train_idx, test_idx, num_classes, max_iter=max_iter
    )
    ica_true_labels = labels[test_idx]
    ica_accuracy = accuracy_score(ica_true_labels, ica_pred_labels)

    # Store in session
    st.session_state.results_ready = True
    st.session_state.train_idx = train_idx
    st.session_state.test_idx = test_idx
    st.session_state.rc_pred_labels = rc_pred_labels
    st.session_state.rc_true_labels = rc_true_labels
    st.session_state.rc_accuracy = rc_accuracy
    st.session_state.rc_no_neighbors = rc_no_neighbors
    st.session_state.ica_pred_labels = ica_pred_labels
    st.session_state.ica_true_labels = ica_true_labels
    st.session_state.ica_accuracy = ica_accuracy
    st.session_state.ica_history = ica_history
    st.session_state.subgraph_size = subgraph_size

# ─── Retrieve results ───
train_idx = st.session_state.train_idx
test_idx = st.session_state.test_idx
rc_pred_labels = st.session_state.rc_pred_labels
rc_true_labels = st.session_state.rc_true_labels
rc_accuracy = st.session_state.rc_accuracy
rc_no_neighbors = st.session_state.rc_no_neighbors
ica_pred_labels = st.session_state.ica_pred_labels
ica_true_labels = st.session_state.ica_true_labels
ica_accuracy = st.session_state.ica_accuracy
ica_history = st.session_state.ica_history

# ─── Task 2: Split Info ───
st.header("✂️ Task 2: Train-Test Split")
c1, c2 = st.columns(2)
c1.metric("Training nodes", f"{len(train_idx)} ({len(train_idx)/len(labels)*100:.1f}%)")
c2.metric("Test nodes", f"{len(test_idx)} ({len(test_idx)/len(labels)*100:.1f}%)")

split_data = []
for i, name in enumerate(class_names):
    split_data.append({
        "Class": name,
        "Train": int(np.sum(labels[train_idx] == i)),
        "Test": int(np.sum(labels[test_idx] == i))
    })
st.dataframe(pd.DataFrame(split_data), use_container_width=True, hide_index=True)

# ─── Task 3: Relational Classifier Results ───
st.header("🗳️ Task 3: Relational Classifier (Majority Voting)")
c1, c2 = st.columns(2)
c1.metric("Accuracy", f"{rc_accuracy*100:.2f}%")
c2.metric("Nodes with no labeled neighbors", rc_no_neighbors)

rc_report = classification_report(rc_true_labels, rc_pred_labels, target_names=class_names, output_dict=True)
rc_report_df = pd.DataFrame(rc_report).T.round(4)
st.dataframe(rc_report_df, use_container_width=True)

# ─── Task 4: ICA Results ───
st.header("🔄 Task 4: Iterative Classification Algorithm (ICA)")

# Convergence table
st.subheader("Convergence History")
hist_df = pd.DataFrame(ica_history)
st.dataframe(hist_df, use_container_width=True, hide_index=True)

# Convergence plot
acc_values = [float(h["Accuracy"]) for h in ica_history]
iter_labels = [h["Iteration"] for h in ica_history]
fig_conv = go.Figure()
fig_conv.add_trace(go.Scatter(x=iter_labels, y=acc_values, mode='lines+markers',
                               name='Accuracy', line=dict(color='green', width=2),
                               marker=dict(size=8)))
fig_conv.update_layout(title="ICA Convergence", xaxis_title="Iteration",
                        yaxis_title="Accuracy", yaxis_tickformat=".4f")
st.plotly_chart(fig_conv, use_container_width=True)

c1, c2 = st.columns(2)
c1.metric("Final ICA Accuracy", f"{ica_accuracy*100:.2f}%")
improvement = ica_accuracy - rc_accuracy
c2.metric("Improvement over Relational", f"{improvement*100:+.2f}%")

ica_report = classification_report(ica_true_labels, ica_pred_labels, target_names=class_names, output_dict=True)
ica_report_df = pd.DataFrame(ica_report).T.round(4)
st.dataframe(ica_report_df, use_container_width=True)

# ─── Task 5: Performance Comparison ───
st.header("📈 Task 5: Performance Evaluation")

# Side-by-side comparison
comp_df = pd.DataFrame({
    "Method": ["Relational Classifier", "Iterative Classifier (ICA)"],
    "Accuracy": [rc_accuracy, ica_accuracy]
})
fig_comp = px.bar(comp_df, x="Method", y="Accuracy", color="Method",
                  text=[f"{rc_accuracy*100:.2f}%", f"{ica_accuracy*100:.2f}%"],
                  title="Accuracy Comparison")
fig_comp.update_layout(yaxis_tickformat=".0%", showlegend=False)
fig_comp.update_yaxes(range=[0, 1])
st.plotly_chart(fig_comp, use_container_width=True)

# Interactive confusion matrices
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Relational Classifier")
    cm_rc = confusion_matrix(rc_true_labels, rc_pred_labels)
    fig_cm_rc = px.imshow(cm_rc, x=list(class_names), y=list(class_names),
                           text_auto=True, color_continuous_scale="Blues",
                           title="Confusion Matrix — Relational")
    fig_cm_rc.update_layout(xaxis_title="Predicted", yaxis_title="True")
    st.plotly_chart(fig_cm_rc, use_container_width=True)

with col_right:
    st.subheader("Iterative Classifier (ICA)")
    cm_ica = confusion_matrix(ica_true_labels, ica_pred_labels)
    fig_cm_ica = px.imshow(cm_ica, x=list(class_names), y=list(class_names),
                            text_auto=True, color_continuous_scale="Greens",
                            title="Confusion Matrix — ICA")
    fig_cm_ica.update_layout(xaxis_title="Predicted", yaxis_title="True")
    st.plotly_chart(fig_cm_ica, use_container_width=True)

# Per-class comparison
st.subheader("Per-Class F1 Score Comparison")
rc_f1 = [rc_report[name]["f1-score"] for name in class_names]
ica_f1 = [ica_report[name]["f1-score"] for name in class_names]
f1_df = pd.DataFrame({
    "Class": list(class_names) * 2,
    "F1-Score": rc_f1 + ica_f1,
    "Method": ["Relational"] * num_classes + ["ICA"] * num_classes
})
fig_f1 = px.bar(f1_df, x="Class", y="F1-Score", color="Method", barmode="group",
                title="Per-Class F1 Score Comparison")
st.plotly_chart(fig_f1, use_container_width=True)

# ─── Task 6: Graph Visualization ───
st.header("🌐 Task 6: Interactive Graph Visualization")

viz_method = st.radio("Show predictions from:", ["ICA", "Relational Classifier"], horizontal=True)

ica_pred_dict = {node: ica_pred_labels[i] for i, node in enumerate(test_idx)}
rc_pred_dict = {node: rc_pred_labels[i] for i, node in enumerate(test_idx)}
pred_dict = ica_pred_dict if viz_method == "ICA" else rc_pred_dict

# BFS subgraph
seed = test_idx[0]
sub_nodes = set()
queue = [seed]
while len(sub_nodes) < st.session_state.subgraph_size and queue:
    current = queue.pop(0)
    if current not in sub_nodes:
        sub_nodes.add(current)
        for neighbor in G.neighbors(current):
            if neighbor not in sub_nodes:
                queue.append(neighbor)
sub_nodes = list(sub_nodes)[:st.session_state.subgraph_size]
subG = G.subgraph(sub_nodes)

pos = nx.spring_layout(subG, seed=42, k=1.5)

# Build Plotly traces
colors_map = px.colors.qualitative.Set1
edge_x, edge_y = [], []
for u, v in subG.edges():
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    edge_x += [x0, x1, None]
    edge_y += [y0, y1, None]

fig_graph = go.Figure()
fig_graph.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines',
                                line=dict(width=0.5, color='#ccc'),
                                hoverinfo='none', name='Edges'))

# Separate correct/incorrect, train/test
for label_idx, name in enumerate(class_names):
    color = colors_map[label_idx % len(colors_map)]
    for category, symbol, sz in [("Train (correct)", "circle", 8),
                                  ("Test correct", "circle", 10),
                                  ("Test incorrect", "triangle-up", 12)]:
        x_pts, y_pts, hover = [], [], []
        for node in subG.nodes():
            true_label = labels[node]
            if node in pred_dict:
                pred = pred_dict[node]
                is_test = True
                correct = (pred == true_label)
            else:
                pred = true_label
                is_test = False
                correct = True

            if pred != label_idx:
                continue

            if category == "Train (correct)" and is_test:
                continue
            if category == "Test correct" and (not is_test or not correct):
                continue
            if category == "Test incorrect" and (not is_test or correct):
                continue

            x_pts.append(pos[node][0])
            y_pts.append(pos[node][1])
            hover.append(
                f"Node: {node}<br>"
                f"True: {class_names[true_label]}<br>"
                f"Pred: {class_names[pred]}<br>"
                f"{'Test' if is_test else 'Train'} | {'✓' if correct else '✗'}"
            )

        if x_pts:
            fig_graph.add_trace(go.Scatter(
                x=x_pts, y=y_pts, mode='markers',
                marker=dict(size=sz, color=color, symbol=symbol,
                            line=dict(width=1.5 if "Test" in category else 0.5,
                                      color='black' if "Test" in category else 'gray')),
                text=hover, hoverinfo='text',
                name=f"{name} — {category}",
                legendgroup=name
            ))

fig_graph.update_layout(
    title=f"Cora Subgraph ({len(sub_nodes)} nodes) — {viz_method} Predictions<br>"
          f"<sub>○ = correct | △ = incorrect | Bold border = test node | Hover for details</sub>",
    showlegend=True, hovermode='closest',
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    height=700
)
st.plotly_chart(fig_graph, use_container_width=True)

# Subgraph stats
test_in_sub = sum(1 for n in sub_nodes if n in pred_dict)
correct_in_sub = sum(1 for n in sub_nodes if n in pred_dict and pred_dict[n] == labels[n])
s1, s2, s3 = st.columns(3)
s1.metric("Subgraph nodes", len(sub_nodes))
s2.metric("Test nodes in subgraph", test_in_sub)
s3.metric("Correctly classified", f"{correct_in_sub}/{test_in_sub}")

# ─── Discussion ───
st.header("💬 Discussion")
st.markdown(f"""
| | Relational Classifier | ICA |
|---|---|---|
| **Accuracy** | {rc_accuracy*100:.2f}% | {ica_accuracy*100:.2f}% |
| **Improvement** | — | {improvement*100:+.2f}% |

**Key observations:**
1. The **Relational Classifier** relies solely on neighbor labels (majority voting) and does NOT use node features. It works well in homophilic networks where connected nodes share the same class.
2. The **Iterative Classifier (ICA)** combines both node features (1,433-dim bag-of-words) and neighbor label summaries, making more informed predictions.
3. ICA's iterative refinement progressively improves predictions by incorporating updated neighbor information through φᵣ.
4. The Cora dataset is highly homophilic, which benefits both methods, but ICA's use of word features gives it an additional advantage.
""")
