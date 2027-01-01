"""Generates authentic multi-page BTech CS college notes & placement prep PDFs for instant demo & eval."""

from __future__ import annotations

from pathlib import Path

SAMPLE_PDFS: list[dict] = [
    {
        "filename": "OS_Unit3_Deadlocks_Paging.pdf",
        "subject": "Operating Systems",
        "doc_type": "notes",
        "doc_id": "sample_os_01",
        "pages": [
            {
                "title": "Operating Systems — Unit 3: Deadlocks & Coffman Conditions",
                "sections": [
                    (
                        "1. What is a Deadlock?",
                        "A deadlock is a state in which a set of processes are permanently blocked because each process "
                        "is holding at least one resource and waiting to acquire a resource currently held by another process "
                        "in the same set. Deadlocks lead to stalled execution and zero throughput for affected jobs.",
                    ),
                    (
                        "2. Four Necessary Coffman Conditions",
                        "A deadlock can arise if and only if all four Coffman conditions hold simultaneously: "
                        "(1) Mutual Exclusion: at least one resource must be held in a non-shareable mode so only one process "
                        "can use it at a time. (2) Hold and Wait: a process holds at least one allocated resource while waiting "
                        "to acquire additional resources held by other processes. (3) No Preemption: resources cannot be forcibly "
                        "taken away; they are released only voluntarily by the holding process after completing its task. "
                        "(4) Circular Wait: there exists a closed chain of waiting processes P0 -> P1 -> ... -> Pn -> P0 "
                        "where each process waits for a resource held by the next.",
                    ),
                    (
                        "3. Deadlock Prevention Techniques",
                        "Deadlock prevention works by structurally violating at least one of the four Coffman conditions "
                        "before execution. To break Hold and Wait, require a process to request all needed resources atomically "
                        "before starting. To break No Preemption, preempt held resources whenever a new request cannot be "
                        "satisfied immediately. To break Circular Wait, impose a strict total ordering on all resource types "
                        "and force every process to request resources in strictly increasing order of resource ID.",
                    ),
                ],
            },
            {
                "title": "Deadlock Avoidance: Banker's Algorithm & Safe State",
                "sections": [
                    (
                        "1. Safe State vs Unsafe State",
                        "A system is in a safe state if there exists at least one safe sequence <P1, P2, ..., Pn> such that "
                        "for every process Pi, the remaining resources Pi may still request can be satisfied by the currently "
                        "available resources plus all resources held by processes Pj where j < i. Every safe state guarantees "
                        "no deadlock; an unsafe state does not guarantee deadlock immediately but removes the safety guarantee.",
                    ),
                    (
                        "2. Banker's Algorithm Data Structures",
                        "Dijkstra's Banker's Algorithm evaluates every resource allocation request dynamically using four "
                        "matrices/vectors for n processes and m resource types: Available[m], Max[n][m], Allocation[n][m], "
                        "and Need[n][m] = Max[n][m] - Allocation[n][m]. Before granting Request_i, the OS checks "
                        "Request_i <= Need_i and Request_i <= Available, tentatively updates state, and executes the safety "
                        "algorithm. If no safe sequence exists, the request is denied and the process waits.",
                    ),
                    (
                        "3. Time Complexity & Placement Tip",
                        "The safety check runs in O(m * n^2) time complexity. In interviews, highlight that Banker's Algorithm "
                        "is rarely used in general-purpose Linux or Windows kernels because processes cannot declare their "
                        "maximum resource demand upfront, and overhead grows quadratically with process count.",
                    ),
                ],
            },
            {
                "title": "CPU Scheduling Algorithms & Placement Comparison",
                "sections": [
                    (
                        "1. Core Scheduling Metrics",
                        "CPU schedulers optimize Turnaround Time (Completion Time - Arrival Time), Waiting Time "
                        "(Turnaround Time - Burst Time), Response Time (first CPU grant - Arrival Time), and CPU Throughput. "
                        "Convoy effect occurs in FCFS when short I/O-bound processes queue behind one long CPU-bound job.",
                    ),
                    (
                        "2. SJF, SRTF, and Round Robin",
                        "Shortest Job First (SJF) and its preemptive variant SRTF minimize average waiting time provably "
                        "for a known set of burst times, though long processes may suffer starvation without aging. "
                        "Round Robin (RR) assigns each ready process a fixed time quantum q (typically 10ms to 100ms), "
                        "delivering low response time ideal for interactive time-sharing systems. If q is too large, RR "
                        "degenerates into FCFS; if q is too small, excessive context-switch overhead degrades throughput.",
                    ),
                ],
            },
            {
                "title": "Virtual Memory, Paging, TLB & Page Replacement",
                "sections": [
                    (
                        "1. Paging and Translation Lookaside Buffer (TLB)",
                        "Paging divides logical memory into fixed-size pages and physical memory into frames of identical size, "
                        "eliminating external fragmentation while leaving small internal fragmentation in the last page of a process. "
                        "A Translation Lookaside Buffer (TLB) is a fast associative hardware cache storing recent page-to-frame "
                        "translations. Effective Memory Access Time (EMAT) = hit_rate * (t_tlb + t_mem) + (1 - hit_rate) * (t_tlb + 2 * t_mem).",
                    ),
                    (
                        "2. Page Replacement Policies: FIFO, LRU & Belady's Anomaly",
                        "When a page fault occurs and no free frame exists, the OS must evict a victim page. "
                        "First-In First-Out (FIFO) evicts the oldest loaded page and can suffer from Belady's Anomaly, where "
                        "increasing the number of allocated frames paradoxically increases the page fault rate. "
                        "Least Recently Used (LRU) evicts the page that has not been referenced for the longest time; it is a "
                        "stack algorithm, so LRU never suffers from Belady's Anomaly. Optimal (Belady's) algorithm gives the "
                        "theoretical minimum fault rate by evicting the page used farthest in the future.",
                    ),
                    (
                        "3. Thrashing & Working Set Model",
                        "Thrashing happens when a process spends more time swapping pages between disk and RAM than executing "
                        "instructions because the sum of working sets exceeds physical RAM frames. Solutions include the Working "
                        "Set model, Page Fault Frequency (PFF) control, and suspending low-priority processes.",
                    ),
                ],
            },
            {
                "title": "Process Synchronization: Mutex, Semaphore & Critical Section",
                "sections": [
                    (
                        "1. Race Condition & Critical Section Requirements",
                        "A race condition occurs when multiple threads read and modify shared state concurrently and the "
                        "final outcome depends on scheduling order. Any valid critical section solution must satisfy three "
                        "properties: Mutual Exclusion, Progress, and Bounded Waiting (no indefinite starvation).",
                    ),
                    (
                        "2. Mutex vs Semaphore (Classic Interview Question)",
                        "A Mutex (mutual exclusion lock) is a binary locking object with strict ownership: only the thread "
                        "that acquired the mutex can unlock it. A Counting Semaphore maintains an integer counter manipulated "
                        "atomically via wait() (P) and signal() (V) operations and has no ownership concept, making semaphores "
                        "ideal for signaling between producer and consumer threads or throttling access to a pool of k identical resources.",
                    ),
                ],
            },
        ],
    },
    {
        "filename": "DBMS_Placement_Notes.pdf",
        "subject": "DBMS",
        "doc_type": "notes",
        "doc_id": "sample_dbms_01",
        "pages": [
            {
                "title": "DBMS Placement Revision — Normalization & Functional Dependencies",
                "sections": [
                    (
                        "1. Why Normalize Relational Tables?",
                        "Normalization decomposes bloated relational schemas to eliminate data redundancy and prevent "
                        "insertion, update, and deletion anomalies. Unnormalized tables duplicate repeated attributes across rows, "
                        "causing inconsistent edits and wasted storage.",
                    ),
                    (
                        "2. Normal Forms: 1NF, 2NF, 3NF, and BCNF",
                        "First Normal Form (1NF) requires atomic, single-valued column entries with no repeating groups. "
                        "Second Normal Form (2NF) is in 1NF and removes partial dependencies, meaning every non-prime attribute "
                        "must depend on the entire composite candidate key, not just a proper subset. "
                        "Third Normal Form (3NF) removes transitive dependencies: for every non-trivial FD X -> Y, either X is "
                        "a superkey or Y is a prime attribute. Boyce-Codd Normal Form (BCNF) is stricter than 3NF: for every "
                        "non-trivial FD X -> Y, X MUST be a superkey. BCNF guarantees lossless-join decomposition but may not "
                        "always preserve every functional dependency, whereas 3NF always guarantees both lossless join and dependency preservation.",
                    ),
                ],
            },
            {
                "title": "Transactions, ACID Properties & Recovery",
                "sections": [
                    (
                        "1. ACID Properties Explained",
                        "Atomicity ensures all operations inside a transaction commit together or roll back entirely (all-or-nothing) "
                        "using undo logs. Consistency preserves database integrity constraints before and after the transaction. "
                        "Isolation ensures concurrent transactions execute without exposing invalid intermediate state to one another. "
                        "Durability guarantees that once a transaction commits, its changes survive power loss or system crashes "
                        "via Write-Ahead Logging (WAL) and redo logs flushed to disk before commit acknowledgment.",
                    ),
                    (
                        "2. Concurrency Anomalies & Isolation Levels",
                        "SQL defines four standard isolation levels trading concurrency against anomalies: Read Uncommitted allows "
                        "dirty reads; Read Committed eliminates dirty reads (PostgreSQL default); Repeatable Read prevents "
                        "non-repeatable reads (MySQL InnoDB default uses MVCC + gap locks to also block phantoms); Serializable "
                        "prevents dirty reads, non-repeatable reads, and phantom reads completely.",
                    ),
                ],
            },
            {
                "title": "Indexing Internals: B-Tree vs B+ Tree in Databases",
                "sections": [
                    (
                        "1. Why Databases Prefer B+ Trees Over B-Trees",
                        "In a B-Tree, both internal nodes and leaf nodes store record data/row pointers, reducing the node "
                        "fanout and increasing disk I/O height. In a B+ Tree, internal nodes hold ONLY routing keys and child "
                        "pointers, allowing far higher branching factor and shorter tree height (typically 3 to 4 disk reads for "
                        "millions of rows). All actual data pointers live exclusively in leaf nodes.",
                    ),
                    (
                        "2. Fast Range Queries with Linked Leaves",
                        "B+ Tree leaf nodes are connected in a sorted doubly linked list. For range queries such as "
                        "SELECT * FROM students WHERE cgpa BETWEEN 8.0 AND 9.5, the engine traverses from root to the first "
                        "matching leaf in O(log_B N) disk I/Os and scans sequentially along leaf pointers without climbing back "
                        "up the tree. That makes B+ Tree indexing the default in InnoDB and PostgreSQL.",
                    ),
                ],
            },
            {
                "title": "Conflict Serializability, Two-Phase Locking & MVCC",
                "sections": [
                    (
                        "1. Conflict Serializability & Precedence Graph",
                        "Two operations conflict if they belong to different transactions, access the same data item, and at "
                        "least one operation is a write. A schedule is conflict serializable if and only if its precedence "
                        "(serialization) graph is acyclic (contains no directed cycle). Detecting a cycle takes O(V + E) via DFS.",
                    ),
                    (
                        "2. Strict 2PL vs MVCC",
                        "Two-Phase Locking (2PL) separates each transaction into a growing phase (acquiring locks) and a "
                        "shrinking phase (releasing locks). Strict 2PL holds all exclusive write locks until commit/abort, "
                        "preventing cascading aborts. Multi-Version Concurrency Control (MVCC) keeps timestamped row versions "
                        "so readers never block writers and writers never block readers, dramatically improving read throughput.",
                    ),
                ],
            },
        ],
    },
    {
        "filename": "DSA_SystemDesign_PYQs_2026.pdf",
        "subject": "Placement PYQs",
        "doc_type": "pyq",
        "doc_id": "sample_pyq_01",
        "pages": [
            {
                "title": "Placement PYQs 2026 — Graphs, Shortest Paths & Dynamic Programming",
                "sections": [
                    (
                        "Q1 [Flipkart / Amazon OA]: Why does Dijkstra fail with negative edge weights?",
                        "Dijkstra's algorithm assumes greedy optimality: once a vertex u is popped from the min-heap with the "
                        "smallest tentative distance, no future path through unvisited vertices can shorten it. Negative edge "
                        "weights violate this monotonicity invariant because an unvisited path could later reduce u's distance. "
                        "Use Bellman-Ford in O(V * E) time when negative edges exist or to detect negative weight cycles. "
                        "With binary heap, Dijkstra runs in O((V + E) log V).",
                    ),
                    (
                        "Q2 [Atlassian / Microsoft]: When to use Dynamic Programming vs Greedy?",
                        "Dynamic Programming (DP) applies when a problem exhibits both Optimal Substructure and Overlapping "
                        "Subproblems, solved via top-down memoization or bottom-up tabulation (e.g., 0/1 Knapsack, LCS, LIS). "
                        "Greedy algorithms work only when a local choice provably leads to a global optimum (greedy-choice "
                        "property), such as Fractional Knapsack, Activity Selection, and Huffman Coding.",
                    ),
                ],
            },
            {
                "title": "Placement PYQs 2026 — System Design & Scalability Fundamentals",
                "sections": [
                    (
                        "Q3 [Razorpay / Swiggy Backend]: How do Consistent Hashing and Load Balancers scale traffic?",
                        "A Load Balancer (L4 TCP or L7 HTTP) distributes incoming traffic across stateless API servers using "
                        "round-robin, least-connections, or weighted routing. Naive modulo hashing hash(key) % N reshuffles "
                        "almost every cache key when a node joins or crashes. Consistent Hashing maps both servers and keys onto "
                        "a circular hash ring [0, 2^32 - 1] with virtual nodes, so adding or removing a node remaps only O(K/N) "
                        "keys on average instead of triggering a cache stampede.",
                    ),
                    (
                        "Q4 [Cred / Uber Interview]: Rate Limiting Algorithms Compared",
                        "Token Bucket allows controlled bursts up to bucket capacity while refilling tokens at a steady rate R "
                        "(used by AWS API Gateway and Stripe). Sliding Window Log tracks exact timestamps per user in Redis "
                        "Sorted Sets for precise enforcement without boundary spikes. Fixed Window Counter is memory-cheap "
                        "using Redis INCR + EXPIRE but allows up to 2x traffic burst right across window boundaries.",
                    ),
                    (
                        "Q5 [Google / Adobe]: REST API Idempotency & CAP Theorem",
                        "An HTTP method is idempotent if executing the exact same request multiple times produces the same "
                        "server state as executing it once (GET, PUT, DELETE are idempotent; POST is not unless paired with an "
                        "Idempotency-Key header). Under the CAP Theorem, during a network Partition (P), a distributed data "
                        "store must trade off between strong Consistency (CP, e.g., ZooKeeper/etcd) and high Availability "
                        "(AP, e.g., DynamoDB/Cassandra with eventual consistency).",
                    ),
                ],
            },
            {
                "title": "Placement PYQs 2026 — Computer Networks & LRU Cache Design",
                "sections": [
                    (
                        "Q6 [Cisco / Goldman Sachs]: TCP Three-Way Handshake vs UDP",
                        "TCP provides reliable, ordered, byte-stream delivery established via the 3-way handshake (SYN, SYN-ACK, "
                        "ACK), using sequence numbers, retransmissions, flow control (sliding window), and congestion control. "
                        "UDP is connectionless and lightweight with no ordering or delivery guarantee, preferred for low-latency "
                        "real-time workloads such as DNS lookups, VoIP, video streaming, and online gaming.",
                    ),
                    (
                        "Q7 [Standard SDE Interview]: Implement O(1) LRU Cache",
                        "Combine a Hash Map (key -> doubly linked list node) with a Doubly Linked List ordered from most "
                        "recently used (head) to least recently used (tail). On get(key), lookup in O(1) and move node to head. "
                        "On put(key, val), insert at head; if capacity is exceeded, evict tail node and delete its map entry "
                        "in O(1) time and O(capacity) space.",
                    ),
                ],
            },
        ],
    },
]


def _build_pdf(output_path: Path, doc_spec: dict) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=12,
        textColor="#18181b",
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=12,
        spaceAfter=6,
        textColor="#14532d",
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=16,
        spaceAfter=8,
        textColor="#27272a",
    )
    meta_style = ParagraphStyle(
        "Meta",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor="#71717a",
        spaceAfter=10,
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=doc_spec["filename"],
    )

    story = []
    total_pages = len(doc_spec["pages"])
    for idx, page in enumerate(doc_spec["pages"], start=1):
        story.append(
            Paragraph(
                f"CiteGuard Demo Pack | Subject: {doc_spec['subject']} | Type: {doc_spec['doc_type'].upper()} | Page {idx} of {total_pages}",
                meta_style,
            )
        )
        story.append(Paragraph(page["title"], title_style))
        for heading, text in page["sections"]:
            story.append(Paragraph(heading, heading_style))
            story.append(Paragraph(text, body_style))
        story.append(Spacer(1, 0.2 * inch))
        if idx < total_pages:
            story.append(PageBreak())

    doc.build(story)


def generate_sample_pdfs(target_dir: Path) -> list[dict]:
    """Generate sample college notes PDFs on disk if missing and return their specs."""
    target_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for spec in SAMPLE_PDFS:
        pdf_path = target_dir / spec["filename"]
        if not pdf_path.exists():
            _build_pdf(pdf_path, spec)
        generated.append({**spec, "path": pdf_path})
    return generated


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "sample_docs"
    specs = generate_sample_pdfs(out)
    print(f"Generated {len(specs)} sample PDFs in {out}")
