package org.example

import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.time.Duration
import kotlin.time.measureTime

/**
 * Represents a point in k-dimensional space.
 *
 * @property coords The coordinates of the point in k-dimensional space
 */
data class Point(val coords: DoubleArray) {
    val k: Int get() = coords.size

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is Point) return false
        return coords.contentEquals(other.coords)
    }

    override fun hashCode(): Int = coords.contentHashCode()

    override fun toString(): String = coords.joinToString(", ", "[", "]")
}

/**
 * Calculates the Euclidean distance between two points.
 *
 * @param p1 First point
 * @param p2 Second point
 * @return The Euclidean distance
 */
fun distance(p1: Point, p2: Point): Double {
    require(p1.k == p2.k) { "Points must have the same dimensionality" }
    var sum = 0.0
    for (i in p1.coords.indices) {
        val diff = p1.coords[i] - p2.coords[i]
        sum += diff * diff
    }
    return sqrt(sum)
}

/**
 * Node in a K-D tree.
 *
 * @property point The point stored at this node
 * @property left Left subtree (points with smaller values in split dimension)
 * @property right Right subtree (points with larger/equal values in split dimension)
 * @property splitDim The dimension used to split at this node
 */
data class KDNode(
    val point: Point,
    var left: KDNode? = null,
    var right: KDNode? = null,
    val splitDim: Int
)

/**
 * K-D Tree implementation for efficient nearest neighbor search in k-dimensional space.
 *
 * @property root The root node of the tree
 * @property k The dimensionality of points in this tree
 */
class KDTree(points: List<Point>) {
    val root: KDNode?
    val k: Int

    init {
        require(points.isNotEmpty()) { "Cannot build tree from empty list" }
        k = points.first().k
        require(points.all { it.k == k }) { "All points must have the same dimensionality" }
        root = buildTree(points.toMutableList(), 0)
    }

    /**
     * Recursively builds a K-D tree from a list of points.
     *
     * @param points List of points to build tree from (will be modified)
     * @param depth Current depth in the tree (used to determine split dimension)
     * @return Root node of the constructed subtree
     */
    private fun buildTree(points: MutableList<Point>, depth: Int): KDNode? {
        if (points.isEmpty()) return null

        val splitDim = depth % k

        // Find median using quickselect (extra credit implementation)
        val medianIdx = points.size / 2
        quickselect(points, medianIdx, splitDim)

        val medianPoint = points[medianIdx]

        // Split into left and right sublists
        val leftPoints = points.subList(0, medianIdx).toMutableList()
        val rightPoints = if (medianIdx + 1 < points.size) {
            points.subList(medianIdx + 1, points.size).toMutableList()
        } else {
            mutableListOf()
        }

        return KDNode(
            point = medianPoint,
            left = buildTree(leftPoints, depth + 1),
            right = buildTree(rightPoints, depth + 1),
            splitDim = splitDim
        )
    }

    /**
     * Quickselect algorithm to find the kth smallest element.
     * Partitions the list so that the element at index k is in its correct sorted position.
     * This is more efficient than full sorting: O(n) average vs O(n log n).
     *
     * @param points List of points to partition
     * @param k Index of element to find
     * @param dim Dimension to compare on
     */
    private fun quickselect(points: MutableList<Point>, k: Int, dim: Int) {
        if (points.size <= 1) return

        var left = 0
        var right = points.size - 1

        while (left < right) {
            val pivotIdx = partition(points, left, right, dim)

            when {
                pivotIdx == k -> return
                pivotIdx < k -> left = pivotIdx + 1
                else -> right = pivotIdx - 1
            }
        }
    }

    /**
     * Partitions a sublist around a pivot element.
     *
     * @param points List to partition
     * @param left Left boundary of sublist
     * @param right Right boundary of sublist
     * @param dim Dimension to compare on
     * @return Final index of the pivot element
     */
    private fun partition(points: MutableList<Point>, left: Int, right: Int, dim: Int): Int {
        val pivotIdx = (left + right) / 2
        val pivotValue = points[pivotIdx].coords[dim]

        // Move pivot to end
        points[pivotIdx] = points[right].also { points[right] = points[pivotIdx] }

        var storeIdx = left
        for (i in left until right) {
            if (points[i].coords[dim] < pivotValue) {
                points[i] = points[storeIdx].also { points[storeIdx] = points[i] }
                storeIdx++
            }
        }

        // Move pivot to its final position
        points[right] = points[storeIdx].also { points[storeIdx] = points[right] }

        return storeIdx
    }

    /**
     * Finds the nearest neighbor to a query point.
     *
     * @param query The point to find the nearest neighbor for
     * @return The nearest point in the tree to the query
     */
    fun nearestNeighbor(query: Point): Point {
        require(query.k == k) { "Query point must have dimensionality $k" }
        require(root != null) { "Cannot search in empty tree" }

        var best = root.point
        var bestDist = distance(query, best)

        nearestNeighborRecursive(root, query, best to bestDist)?.let { (newBest, newDist) ->
            best = newBest
            bestDist = newDist
        }

        return best
    }

    /**
     * Recursively searches for the nearest neighbor.
     *
     * @param node Current node being examined
     * @param query Query point
     * @param current Current best point and its distance
     * @return Updated best point and distance, or null if no improvement
     */
    private fun nearestNeighborRecursive(
        node: KDNode?,
        query: Point,
        current: Pair<Point, Double>
    ): Pair<Point, Double>? {
        if (node == null) return null

        var (best, bestDist) = current

        // Check current node
        val dist = distance(query, node.point)
        if (dist < bestDist) {
            best = node.point
            bestDist = dist
        }

        // Determine which side to search first
        val splitDim = node.splitDim
        val goLeft = query.coords[splitDim] < node.point.coords[splitDim]
        val firstChild = if (goLeft) node.left else node.right
        val secondChild = if (goLeft) node.right else node.left

        // Search the near side
        nearestNeighborRecursive(firstChild, query, best to bestDist)?.let { (newBest, newDist) ->
            best = newBest
            bestDist = newDist
        }

        // Check if we need to search the far side
        val distToSplitPlane = kotlin.math.abs(query.coords[splitDim] - node.point.coords[splitDim])
        if (distToSplitPlane < bestDist) {
            nearestNeighborRecursive(secondChild, query, best to bestDist)?.let { (newBest, newDist) ->
                best = newBest
                bestDist = newDist
            }
        }

        return best to bestDist
    }
}

/**
 * Brute force nearest neighbor search.
 *
 * @param points List of points to search through
 * @param query Query point
 * @return The nearest point to the query
 */
fun bruteForceNearest(points: List<Point>, query: Point): Point {
    require(points.isNotEmpty()) { "Cannot search in empty list" }
    require(points.all { it.k == query.k }) { "All points must have same dimensionality" }

    var best = points[0]
    var bestDist = distance(query, best)

    for (i in 1 until points.size) {
        val dist = distance(query, points[i])
        if (dist < bestDist) {
            best = points[i]
            bestDist = dist
        }
    }

    return best
}

/**
 * Generates a random point in k-dimensional space with coordinates in [0, 1).
 *
 * @param k Dimensionality of the point
 * @param random Random number generator to use
 * @return A random k-dimensional point
 */
fun randomPoint(k: Int, random: Random = Random): Point {
    return Point(DoubleArray(k) { random.nextDouble() })
}

/**
 * Benchmark K-D Tree against brute force nearest neighbor.
 * 1000 test points will be generated to test against the training points.
 *
 * @param k The dimensionality of the dataset to create
 * @param numPoints The number of points to use to match against (1000 test points will be used)
 * @return Triple of Duration objects: (tree build time, tree query time, brute force time)
 */
fun runExperiment(k: Int, numPoints: Int): Triple<Duration, Duration, Duration> {
    val random = Random(42) // Fixed seed for reproducibility

    // Generate training points
    val trainingPoints = List(numPoints) { randomPoint(k, random) }

    // Generate test points
    val testPoints = List(1000) { randomPoint(k, random) }

    // Time K-D tree construction
    var tree: KDTree? = null
    val buildTime = measureTime {
        tree = KDTree(trainingPoints)
    }

    // Time K-D tree queries
    val kdQueryTime = measureTime {
        for (query in testPoints) {
            tree!!.nearestNeighbor(query)
        }
    }

    // Time brute force queries
    val bruteForceTime = measureTime {
        for (query in testPoints) {
            bruteForceNearest(trainingPoints, query)
        }
    }

    return Triple(buildTime, kdQueryTime, bruteForceTime)
}

fun main() {
    println("K-D Tree vs Brute Force Nearest Neighbor Benchmark")
    println("=" .repeat(70))
    println()

    val kValues = listOf(2, 3, 5, 10, 20)
    val numPointsValues = listOf(10, 100, 1000, 10000)

    println("Testing with 1000 query points for each configuration")
    println()

    for (k in kValues) {
        println("Dimensionality k = $k")
        println("-".repeat(70))
        println("%-15s %-20s %-20s %-20s".format("Num Points", "Build Time", "KD Query Time", "Brute Force Time"))

        for (numPoints in numPointsValues) {
            val (buildTime, kdQueryTime, bruteForceTime) = runExperiment(k, numPoints)

            println("%-15d %-20s %-20s %-20s".format(
                numPoints,
                buildTime.toString(),
                kdQueryTime.toString(),
                bruteForceTime.toString()
            ))
        }

        println()
    }
}