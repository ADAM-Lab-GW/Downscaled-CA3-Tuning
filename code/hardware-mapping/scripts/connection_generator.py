import numpy as np
import random
from collections import defaultdict


def greedy_connection_generator(
    pre_N,
    post_N,
    pre_K,
    post_K,
    target_density,
    min_accept_frac=0.95,
    decay=0.995,
    max_tries=5000,
    fallback_K=None,
    seed=None,
    include_overlap=False,
    blocks_to_fallback=None,
):
    """
    Generate a sparse connection matrix using a greedy block-placement algorithm.

    Repeatedly samples random pre_K x post_K blocks of neurons and accepts a
    block when the fraction of still-available (non-duplicate) edges meets
    min_accept_frac. When no block is accepted within max_tries, the threshold
    is decayed by `decay`. If fallback_K is given, the kernel shrinks to that
    size on the first failed round (matching the Pyr->Pyr notebook behaviour
    where K falls from 25 to 5 before threshold decay begins).

    Parameters
    ----------
    pre_N : int
        Number of pre-synaptic neurons.
    post_N : int
        Number of post-synaptic neurons.
    pre_K : int
        Starting block (kernel) size for the pre-synaptic dimension.
    post_K : int
        Starting block (kernel) size for the post-synaptic dimension.
    target_density : float
        Target connection density in [0, 1].
    min_accept_frac : float
        Initial minimum fraction of available (non-duplicate) edges required
        to accept a proposed block.
    decay : float
        Multiplicative factor applied to min_accept_frac each time no block
        can be placed within max_tries attempts.
    max_tries : int
        Maximum placement attempts per block before decaying the threshold.
    fallback_K : int, optional
        If provided, both pre_K and post_K are replaced by this value on the
        first failed round. Threshold decay still applies on subsequent failures.
    seed : int, optional
        Random seed for reproducibility.
    include_overlap : bool
        If False (default), only unique (non-duplicate) edges count toward the
        target edge count — the algorithm runs until the target density of
        distinct connections is reached.
        If True, duplicate edges (connections already placed by a prior block)
        also count toward the target — the algorithm terminates sooner but the
        actual unique-connection density will be lower than the target.

    Returns
    -------
    mappings : list of (np.ndarray, np.ndarray)
        Ordered list of accepted blocks; each entry is
        (pre_neuron_indices, post_neuron_indices).
    connection_matrix : np.ndarray, shape (pre_N, post_N)
        Binary connection matrix (1 = connected, 0 = not connected).
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    target_edges = pre_N * post_N * target_density

    connection_matrix = np.zeros((pre_N, post_N), dtype=int)
    residuals = np.ones((pre_N, post_N), dtype=int)

    # pre_capacity[i]  = remaining unique post neurons i can still connect to  (max = post_N)
    # post_capacity[j] = remaining unique pre  neurons that can still connect to j (max = pre_N)
    pre_capacity = np.ones(pre_N, dtype=int) * post_N
    post_capacity = np.ones(post_N, dtype=int) * pre_N

    current_pre_K = pre_K
    current_post_K = post_K
    edges_used = 0
    mappings = []
    accept_frac = min_accept_frac
    total_attempts = 0
    fallback_applied = False
    blocks_placed = 0

    while edges_used < target_edges:
        accepted = False

        for attempt in range(max_tries):
            total_attempts += 1

            pre_synaptic_neurons = np.random.choice(
                pre_N,
                size=current_pre_K,
                replace=False,
                p=pre_capacity / np.sum(pre_capacity),
            )
            try:
                post_synaptic_neurons = np.random.choice(
                    post_N,
                    size=current_post_K,
                    replace=False,
                    p=post_capacity / np.sum(post_capacity),
                )
            except ValueError as e:
                print(
                    f"WARNING: caught exception sampling post-synaptic neurons — "
                    f"no valid block can be formed. Exiting early.\n"
                    f"  {e}\n"
                    f"  {edges_used:.0f} / {target_edges:.0f} edges placed "
                    f"(actual density {edges_used / (pre_N * post_N):.4f} "
                    f"vs target {target_density:.4f})."
                )
                return mappings, connection_matrix

            available_edges = sum(
                1
                for pre in pre_synaptic_neurons
                for post in post_synaptic_neurons
                if residuals[pre][post] != 0
            )

            frac_available = available_edges / (current_pre_K * current_post_K)

            if frac_available >= accept_frac:
                for i in pre_synaptic_neurons:
                    for j in post_synaptic_neurons:
                        if residuals[i][j] != 0:
                            # new connection — decrement capacity and count it
                            pre_capacity[i] -= 1
                            post_capacity[j] -= 1
                            edges_used += 1
                        elif include_overlap:
                            # duplicate — count toward target only if flag is set
                            edges_used += 1
                        connection_matrix[i][j] += 1
                        residuals[i][j] = 0

                mappings.append((pre_synaptic_neurons, post_synaptic_neurons))
                blocks_placed += 1
                if (blocks_to_fallback is not None and not fallback_applied
                        and blocks_placed >= blocks_to_fallback and fallback_K is not None):
                    current_pre_K = min(current_pre_K, fallback_K)
                    current_post_K = min(current_post_K, fallback_K)
                    fallback_applied = True
                accepted = True
                break

        if not accepted:
            if fallback_K is not None and not fallback_applied:
                current_pre_K = min(current_pre_K, fallback_K)
                current_post_K = min(current_post_K, fallback_K)
                fallback_applied = True
            accept_frac *= decay

    unique_edges = int(np.sum(connection_matrix > 0))
    total_mapped = int(np.sum(connection_matrix))
    overlap_count = total_mapped - unique_edges
    unique_density = unique_edges / (pre_N * post_N)
    total_density = total_mapped / (pre_N * post_N)
    print(f"Total attempts    : {total_attempts}")
    print(f"Final accept_frac : {accept_frac:.6f}")
    print(
        f"Unique connections: {unique_edges} / {target_edges:.0f} "
        f"(unique density {unique_density:.4f} vs target {target_density:.4f})"
    )
    print(
        f"Total mapped edges: {total_mapped} "
        f"(density incl. overlaps {total_density:.4f}, {overlap_count} duplicate placements)"
    )
    if include_overlap:
        print(
            f"  [overlap mode] termination used total mapped edges ({total_mapped}) "
            f"vs target ({target_edges:.0f})"
        )
    else:
        print(
            f"  [unique mode]  termination used unique connections ({unique_edges}) "
            f"vs target ({target_edges:.0f})"
        )

    return mappings, connection_matrix


def full_connection_generator(pre_N, post_N, post_chunk_size=25):
    """
    Generate a fully-dense connection mapping by connecting all pre-synaptic
    neurons to every post-synaptic neuron in fixed-size post chunks.

    Suitable for connection types with ~100 % density (e.g. Bas->Pyr,
    MFA->Pyr). The entire pre population is paired with successive slices of
    post neurons of width post_chunk_size.

    Parameters
    ----------
    pre_N : int
        Number of pre-synaptic neurons.
    post_N : int
        Number of post-synaptic neurons.
    post_chunk_size : int
        Number of post-synaptic neurons per block (default 25).

    Returns
    -------
    mappings : list of (list, list)
        Each entry is (pre_neuron_indices, post_neuron_indices).
    connection_matrix : np.ndarray, shape (pre_N, post_N)
        Full binary connection matrix (all ones).
    """
    connection_matrix = np.ones((pre_N, post_N), dtype=int)
    mappings = []
    pre = list(range(pre_N))

    n = 0
    while n < post_N:
        post = list(range(n, min(n + post_chunk_size, post_N)))
        mappings.append((pre, post))
        n += post_chunk_size

    return mappings, connection_matrix


def exact_connection_generator(sim, pre_group_id, post_group_id):
    """
    Generate a one-to-one mapping of every synapse in a CARLsim simulation
    between two groups, with each synapse as its own entry.

    Iterates directly over sim.synapses and emits one (pre, post) pair per
    synapse — no tiling, no blocks, no randomness.

    Parameters
    ----------
    sim : Simulation
        Loaded CARLsim Simulation object.
    pre_group_id : int
        Index of the pre-synaptic group in sim.groups.
    post_group_id : int
        Index of the post-synaptic group in sim.groups.

    Returns
    -------
    mappings : list of ([int], [int])
        Each entry is ([pre_neuron_id], [post_neuron_id]) for one synapse.
    connection_matrix : np.ndarray, shape (pre_N, post_N)
        Exact binary connection matrix built from the simulation synapses.
    """
    pre_group = sim.groups[pre_group_id]
    post_group = sim.groups[post_group_id]
    pre_N = pre_group.sizeX * pre_group.sizeY * pre_group.sizeZ
    post_N = post_group.sizeX * post_group.sizeY * post_group.sizeZ

    connection_matrix = np.zeros((pre_N, post_N), dtype=int)
    mappings = []

    for syn in sim.synapses[0]:
        if syn.gGrpIdPre == pre_group_id and syn.gGrpIdPost == post_group_id:
            connection_matrix[syn.grpNIdPre][syn.grpNIdPost] = 1
            mappings.append(([syn.grpNIdPre], [syn.grpNIdPost]))

    actual_density = np.sum(connection_matrix) / (pre_N * post_N)
    print(f"Exact connections : {len(mappings)}")
    print(f"Actual density    : {actual_density:.4f}")

    return mappings, connection_matrix


def grouped_exact_connection_generator(sim, pre_group_id, post_group_id, block_size=25):
    """
    Generate exact mappings grouped by pre-synaptic neuron into 1xN blocks.

    For each pre-synaptic neuron, all of its actual post-synaptic targets are
    collected and chunked into blocks of at most `block_size` post neurons.
    This produces far fewer blocks than exact_connection_generator (one per
    synapse) while remaining bit-perfect — no spurious connections are added.

    Parameters
    ----------
    sim : Simulation
        Loaded CARLsim Simulation object.
    pre_group_id : int
        Index of the pre-synaptic group in sim.groups.
    post_group_id : int
        Index of the post-synaptic group in sim.groups.
    block_size : int
        Maximum number of post-synaptic neurons per block (default 25).

    Returns
    -------
    mappings : list of ([int], [int])
        Each entry is ([pre_neuron_id], [post_neuron_id, ...]) for one block.
    connection_matrix : np.ndarray, shape (pre_N, post_N)
        Exact binary connection matrix built from the simulation synapses.
    """
    pre_group = sim.groups[pre_group_id]
    post_group = sim.groups[post_group_id]
    pre_N = pre_group.sizeX * pre_group.sizeY * pre_group.sizeZ
    post_N = post_group.sizeX * post_group.sizeY * post_group.sizeZ

    connection_matrix = np.zeros((pre_N, post_N), dtype=int)
    post_targets = defaultdict(list)

    for syn in sim.synapses[0]:
        if syn.gGrpIdPre == pre_group_id and syn.gGrpIdPost == post_group_id:
            connection_matrix[syn.grpNIdPre][syn.grpNIdPost] = 1
            post_targets[syn.grpNIdPre].append(syn.grpNIdPost)

    mappings = []
    for pre_id in sorted(post_targets):
        posts = post_targets[pre_id]
        for i in range(0, len(posts), block_size):
            mappings.append(([pre_id], posts[i:i + block_size]))

    actual_density = np.sum(connection_matrix) / (pre_N * post_N)
    print(f"Exact connections : {int(np.sum(connection_matrix))}")
    print(f"Blocks emitted    : {len(mappings)}")
    print(f"Actual density    : {actual_density:.4f}")

    return mappings, connection_matrix


def format_mappings_to_csv(mappings, all_used=None, tile_size=25):
    """
    Serialise a mappings list to the Daffodil hardware CSV format.

    Each block is emitted as three lines::

        k,x,y
        pre_0,pre_1,...,pre_n
        post_0,post_1,...,post_m

    where k is the hardware tile/device index and (x, y) is the top-left
    offset of the block within that tile. Placement uses a first-fit search
    across all allocated tiles (from tile 0 forward), with a quick capacity
    pre-check before the full 2D scan to skip obviously-full tiles. A new
    tile is appended only when no existing tile can fit the block.

    Passing `all_used` between calls allows multiple connection types to share
    tiles — earlier tiles that have remaining space will be backfilled.

    Parameters
    ----------
    mappings : list of (array-like, array-like)
        Output of greedy_connection_generator or full_connection_generator.
    all_used : list of np.ndarray, optional
        Accumulated list of (tile_size, tile_size) bool occupancy arrays from
        previous calls. Pass the value returned by the previous call to
        continue packing into the same tile set. None starts fresh.
    tile_size : int
        Crossbar tile dimension (default 25 for Daffodil).

    Returns
    -------
    output_str : str
        CSV-formatted string ready to write to a file.
    all_used : list of np.ndarray
        Updated occupancy state — pass to the next call to continue packing.
    """
    if all_used is None:
        all_used = []

    lines = []
    last_pre_len = None
    last_post_len = None
    search_from_k = 0

    for pre, post in mappings:
        pre_len = len(pre)
        post_len = len(post)
        block_cells = pre_len * post_len

        # Only reset to tile 0 when block shape changes — same-size blocks
        # can never fit earlier than where the previous one was placed.
        if pre_len != last_pre_len or post_len != last_post_len:
            search_from_k = 0
            last_pre_len = pre_len
            last_post_len = post_len

        placed = False
        for k in range(search_from_k, len(all_used)):
            used = all_used[k]
            if tile_size * tile_size - int(used.sum()) < block_cells:
                continue
            for y in range(tile_size - post_len + 1):
                for x in range(tile_size - pre_len + 1):
                    if not used[y:y + post_len, x:x + pre_len].any():
                        lines.append(f"{k},{x},{y}")
                        lines.append(",".join(map(str, pre)))
                        lines.append(",".join(map(str, post)))
                        used[y:y + post_len, x:x + pre_len] = True
                        search_from_k = k
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break

        if not placed:
            k = len(all_used)
            used = np.zeros((tile_size, tile_size), dtype=bool)
            used[0:post_len, 0:pre_len] = True
            all_used.append(used)
            lines.append(f"{k},0,0")
            lines.append(",".join(map(str, pre)))
            lines.append(",".join(map(str, post)))
            search_from_k = k

    return "\n".join(lines) + "\n", all_used