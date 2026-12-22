package demo.living;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** Runs where the demo runs: on the GPU if there is one. */
class WorldTest {

    private static final int X = 60;
    private static final int Y = 56;
    private World world;

    @BeforeEach
    void create() throws Exception {
        world = new World(Creatures.NAMES.size(), "/living.safetensors");
    }

    @AfterEach
    void close() {
        world.close();
    }

    private float[] live(int steps) {
        float[] seen = null;
        for (int i = 0; i < steps; i += 4) {
            seen = world.live(4);
        }
        return seen;
    }

    /** Mean squared distance between what grew around X, Y and the picture. */
    private static double error(float[] seen, int kind) throws Exception {
        int side = Training.SIDE;
        float[] picture = Creatures.picture(Creatures.NAMES.get(kind), side, Training.SIZE);
        double sum = 0;
        for (int c = 0; c < 4; c++) {
            for (int y = 0; y < side; y++) {
                for (int x = 0; x < side; x++) {
                    double d = seen[(c * World.HEIGHT + Y - side / 2 + y) * World.WIDTH + X - side / 2 + x] - picture[(c * side + y) * side + x];
                    sum += d * d;
                }
            }
        }
        return sum / picture.length;
    }

    @Test
    void everyCreatureGrowsFromOneCellAndStays() throws Exception {
        for (int kind = 0; kind < Creatures.NAMES.size(); kind++) {
            world.clear();
            world.plant(kind, X, Y);
            double grown = error(live(200), kind);
            double old = error(live(600), kind);
            System.out.printf("%s: error %.4f after 200 steps, %.4f after 800%n", Creatures.NAMES.get(kind), grown, old);
            assertTrue(grown < 0.02, Creatures.NAMES.get(kind) + " did not grow: " + grown);
            assertTrue(old < 0.03, Creatures.NAMES.get(kind) + " did not last: " + old);
        }
    }

    @Test
    void aCutHeals() throws Exception {
        for (int kind = 0; kind < Creatures.NAMES.size(); kind++) {
            world.clear();
            world.plant(kind, X, Y);
            double whole = error(live(200), kind);
            world.cut(X + 10, Y, 11);
            double cut = error(world.live(0), kind);
            double healed = error(live(240), kind);
            System.out.printf("%s: error %.4f before the cut, %.4f after it, %.4f healed%n", Creatures.NAMES.get(kind), whole, cut, healed);
            // a creature changes a little with age, so compare with the damage that the cut did
            assertTrue(healed < 0.015 && cut - healed > (cut - whole) / 2, Creatures.NAMES.get(kind) + " did not heal: " + cut + ", then " + healed);
        }
    }

    @Test
    void aCreatureBecomesAnother() throws Exception {
        world.plant(0, X, Y);
        live(200);
        world.plant(1, X + 3, Y - 2);
        assertEquals(1, world.creatures());
        double error = error(live(300), 1);
        assertTrue(error < 0.02, "not a butterfly: " + error);
    }

    @Test
    void nothingGrowsFromNothing() {
        assertArrayEquals(new float[4 * World.WIDTH * World.HEIGHT], live(20), 1e-9f); // -0 is nothing too
    }

    @Test
    void theGpuAgreesWithPlainJava() {
        world.plant(2, X, Y);
        float[] here = live(24);
        world.clear();
        float[] plain = JitnnRuntime.with(Backend.REFERENCE, () -> {
            try (var other = new World(Creatures.NAMES.size(), "/living.safetensors")) {
                other.plant(2, X, Y);
                float[] seen = null;
                for (int i = 0; i < 24; i += 4) {
                    seen = other.live(4);
                }
                return seen;
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        });
        assertArrayEquals(plain, here, 2e-3f);
    }
}
