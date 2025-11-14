package org.example

import kotlin.test.*
import kotlin.math.abs

class KDTreeTest {

    @Test
    fun testPointCreationAndEquality() {
        val p1 = Point(doubleArrayOf(1.0, 2.0, 3.0))
        val p2 = Point(doubleArrayOf(1.0, 2.0, 3.0))
        val p3 = Point(doubleArrayOf(1.0, 2.0, 4.0))

        assertEquals(3, p1.k)
        assertEquals(p1, p2)
        assertNotEquals(p1, p3)
    }

    @Test
    fun testDistance() {
        val p1 = Point(doubleArrayOf(0.0, 0.0))
        val p2 = Point(doubleArrayOf(3.0, 4.0))

        assertEquals(5.0, distance(p1, p2), 1e-10)
    }

    @Test
    fun testDistanceDifferentDimensions() {
        val p1 = Point(doubleArrayOf(1.0, 2.0))
        val p2 = Point(doubleArrayOf(1.0, 2.0, 3.0))

        assertFailsWith<IllegalArgumentException> {
            distance(p1, p2)
        }
    }

    @Test
    fun testDistanceHighDimensional() {
        val p1 = Point(doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0))
        val p2 = Point(doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0))

        assertEquals(0.0, distance(p1, p2), 1e-10)
    }

    @Test
    fun testKDTreeConstruction() {
        val points = listOf(
            Point(doubleArrayOf(2.0, 3.0)),
            Point(doubleArrayOf(5.0, 4.0)),
            Point(doubleArrayOf(9.0, 6.0)),
            Point(doubleArrayOf(4.0, 7.0)),
            Point(doubleArrayOf(8.0, 1.0))
        )

        val tree = KDTree(points)
        assertNotNull(tree.root)
        assertEquals(2, tree.k)
    }

    @Test
    fun testKDTreeEmptyList() {
        assertFailsWith<IllegalArgumentException> {
            KDTree(emptyList())
        }
    }

    @Test
    fun testKDTreeInconsistentDimensions() {
        val points = listOf(
            Point(doubleArrayOf(1.0, 2.0)),
            Point(doubleArrayOf(3.0, 4.0, 5.0))
        )

        assertFailsWith<IllegalArgumentException> {
            KDTree(points)
        }
    }

    @Test
    fun testKDTreeSinglePoint() {
        val point = Point(doubleArrayOf(1.0, 2.0))
        val tree = KDTree(listOf(point))

        assertNotNull(tree.root)
        assertEquals(point, tree.root!!.point)
        assertNull(tree.root!!.left)
        assertNull(tree.root!!.right)
    }

    @Test
    fun testNearestNeighborSimple() {
        val points = listOf(
            Point(doubleArrayOf(2.0, 3.0)),
            Point(doubleArrayOf(5.0, 4.0)),
            Point(doubleArrayOf(9.0, 6.0)),
            Point(doubleArrayOf(4.0, 7.0)),
            Point(doubleArrayOf(8.0, 1.0))
        )

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(2.0, 3.0))
        val nearest = tree.nearestNeighbor(query)

        assertEquals(query, nearest)
    }

    @Test
    fun testNearestNeighborNotExactMatch() {
        val points = listOf(
            Point(doubleArrayOf(2.0, 3.0)),
            Point(doubleArrayOf(5.0, 4.0)),
            Point(doubleArrayOf(9.0, 6.0)),
            Point(doubleArrayOf(4.0, 7.0)),
            Point(doubleArrayOf(8.0, 1.0))
        )

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(2.1, 3.1))
        val nearest = tree.nearestNeighbor(query)

        // Should find (2.0, 3.0) as nearest
        assertEquals(Point(doubleArrayOf(2.0, 3.0)), nearest)
    }

    @Test
    fun testNearestNeighborCornerCase() {
        val points = listOf(
            Point(doubleArrayOf(0.0, 0.0)),
            Point(doubleArrayOf(10.0, 10.0))
        )

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(1.0, 1.0))
        val nearest = tree.nearestNeighbor(query)

        // (0, 0) is closer than (10, 10)
        assertEquals(Point(doubleArrayOf(0.0, 0.0)), nearest)
    }

    @Test
    fun testNearestNeighborHighDimensional() {
        val points = listOf(
            Point(doubleArrayOf(1.0, 2.0, 3.0, 4.0)),
            Point(doubleArrayOf(5.0, 6.0, 7.0, 8.0)),
            Point(doubleArrayOf(2.0, 3.0, 4.0, 5.0))
        )

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(1.5, 2.5, 3.5, 4.5))
        val nearest = tree.nearestNeighbor(query)

        // Should be closest to (2.0, 3.0, 4.0, 5.0)
        assertEquals(Point(doubleArrayOf(2.0, 3.0, 4.0, 5.0)), nearest)
    }

    @Test
    fun testNearestNeighborWrongDimension() {
        val points = listOf(
            Point(doubleArrayOf(1.0, 2.0)),
            Point(doubleArrayOf(3.0, 4.0))
        )

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(1.0, 2.0, 3.0))

        assertFailsWith<IllegalArgumentException> {
            tree.nearestNeighbor(query)
        }
    }

    @Test
    fun testBruteForceNearest() {
        val points = listOf(
            Point(doubleArrayOf(2.0, 3.0)),
            Point(doubleArrayOf(5.0, 4.0)),
            Point(doubleArrayOf(9.0, 6.0)),
            Point(doubleArrayOf(4.0, 7.0)),
            Point(doubleArrayOf(8.0, 1.0))
        )

        val query = Point(doubleArrayOf(2.1, 3.1))
        val nearest = bruteForceNearest(points, query)

        assertEquals(Point(doubleArrayOf(2.0, 3.0)), nearest)
    }

    @Test
    fun testBruteForceEmptyList() {
        val query = Point(doubleArrayOf(1.0, 2.0))

        assertFailsWith<IllegalArgumentException> {
            bruteForceNearest(emptyList(), query)
        }
    }

    @Test
    fun testBruteForceInconsistentDimensions() {
        val points = listOf(
            Point(doubleArrayOf(1.0, 2.0)),
            Point(doubleArrayOf(3.0, 4.0))
        )
        val query = Point(doubleArrayOf(1.0, 2.0, 3.0))

        assertFailsWith<IllegalArgumentException> {
            bruteForceNearest(points, query)
        }
    }

    @Test
    fun testKDTreeVsBruteForceConsistency() {
        // Generate random points and verify both methods return same nearest neighbor
        val points = List(50) {
            Point(doubleArrayOf(
                kotlin.random.Random.nextDouble(0.0, 100.0),
                kotlin.random.Random.nextDouble(0.0, 100.0)
            ))
        }

        val tree = KDTree(points)
        val queries = List(20) {
            Point(doubleArrayOf(
                kotlin.random.Random.nextDouble(0.0, 100.0),
                kotlin.random.Random.nextDouble(0.0, 100.0)
            ))
        }

        for (query in queries) {
            val kdResult = tree.nearestNeighbor(query)
            val bruteResult = bruteForceNearest(points, query)

            // Both should find the same nearest neighbor
            val kdDist = distance(query, kdResult)
            val bruteDist = distance(query, bruteResult)

            assertTrue(abs(kdDist - bruteDist) < 1e-10,
                "KD tree and brute force found different nearest neighbors")
        }
    }

    @Test
    fun testKDTreeVsBruteForceConsistency3D() {
        // Test in 3D space
        val points = List(30) {
            Point(doubleArrayOf(
                kotlin.random.Random.nextDouble(0.0, 100.0),
                kotlin.random.Random.nextDouble(0.0, 100.0),
                kotlin.random.Random.nextDouble(0.0, 100.0)
            ))
        }

        val tree = KDTree(points)
        val queries = List(10) {
            Point(doubleArrayOf(
                kotlin.random.Random.nextDouble(0.0, 100.0),
                kotlin.random.Random.nextDouble(0.0, 100.0),
                kotlin.random.Random.nextDouble(0.0, 100.0)
            ))
        }

        for (query in queries) {
            val kdResult = tree.nearestNeighbor(query)
            val bruteResult = bruteForceNearest(points, query)

            val kdDist = distance(query, kdResult)
            val bruteDist = distance(query, bruteResult)

            assertTrue(abs(kdDist - bruteDist) < 1e-10)
        }
    }

    @Test
    fun testRandomPointGeneration() {
        val point = randomPoint(5)

        assertEquals(5, point.k)

        // All coordinates should be in [0, 1)
        for (coord in point.coords) {
            assertTrue(coord >= 0.0 && coord < 1.0)
        }
    }

    @Test
    fun testTreeStructureValid() {
        // Verify tree structure follows K-D tree invariants
        val points = listOf(
            Point(doubleArrayOf(7.0, 2.0)),
            Point(doubleArrayOf(5.0, 4.0)),
            Point(doubleArrayOf(9.0, 6.0)),
            Point(doubleArrayOf(2.0, 3.0)),
            Point(doubleArrayOf(4.0, 7.0)),
            Point(doubleArrayOf(8.0, 1.0))
        )

        val tree = KDTree(points)

        // Verify the structure maintains K-D tree properties
        fun verifyNode(node: KDNode?, depth: Int) {
            if (node == null) return

            val dim = depth % tree.k
            assertEquals(dim, node.splitDim)

            // Check left subtree has smaller values in split dimension
            node.left?.let { left ->
                assertTrue(left.point.coords[dim] < node.point.coords[dim])
                verifyNode(left, depth + 1)
            }

            // Check right subtree has larger/equal values in split dimension
            node.right?.let { right ->
                assertTrue(right.point.coords[dim] >= node.point.coords[dim])
                verifyNode(right, depth + 1)
            }
        }

        verifyNode(tree.root, 0)
    }

    @Test
    fun testLargeDataset() {
        // Test with a larger dataset to ensure scalability
        val points = List(1000) {
            Point(doubleArrayOf(
                kotlin.random.Random.nextDouble(),
                kotlin.random.Random.nextDouble()
            ))
        }

        val tree = KDTree(points)
        val query = randomPoint(2)

        val kdResult = tree.nearestNeighbor(query)
        val bruteResult = bruteForceNearest(points, query)

        val kdDist = distance(query, kdResult)
        val bruteDist = distance(query, bruteResult)

        assertTrue(abs(kdDist - bruteDist) < 1e-10)
    }

    @Test
    fun testAllPointsSame() {
        // Edge case: all points are identical
        val samePoint = Point(doubleArrayOf(5.0, 5.0))
        val points = List(10) { samePoint }

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(5.1, 5.1))

        val nearest = tree.nearestNeighbor(query)
        assertEquals(samePoint, nearest)
    }

    @Test
    fun testRunExperimentBasic() {
        // Just verify the experiment runs without errors
        val (buildTime, kdTime, bruteTime) = runExperiment(k = 2, numPoints = 100)

        assertTrue(buildTime.inWholeNanoseconds > 0)
        assertTrue(kdTime.inWholeNanoseconds > 0)
        assertTrue(bruteTime.inWholeNanoseconds > 0)
    }

    @Test
    fun testDuplicatePoints() {
        // Test with some duplicate points
        val points = listOf(
            Point(doubleArrayOf(1.0, 1.0)),
            Point(doubleArrayOf(1.0, 1.0)),
            Point(doubleArrayOf(5.0, 5.0)),
            Point(doubleArrayOf(5.0, 5.0)),
            Point(doubleArrayOf(9.0, 9.0))
        )

        val tree = KDTree(points)
        val query = Point(doubleArrayOf(1.1, 1.1))
        val nearest = tree.nearestNeighbor(query)

        // Should find one of the (1.0, 1.0) points
        assertEquals(1.0, nearest.coords[0], 1e-10)
        assertEquals(1.0, nearest.coords[1], 1e-10)
    }
}