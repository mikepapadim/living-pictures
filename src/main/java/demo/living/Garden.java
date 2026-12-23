package demo.living;

import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CopyOnWriteArraySet;
import java.util.function.Consumer;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import org.jboss.logging.Logger;

/** Keeps one world alive, for everybody who looks at it. It stands still while nobody does. */
@ApplicationScoped
public class Garden {

    private static final int FRAME = 33; // ms
    private static final Logger LOG = Logger.getLogger("World");

    /** @param millis for one step of all cells @param device where the cells live */
    public record Status(boolean ready, String problem, String device, double millis, long steps, int creatures, int watching) {
    }

    private final ConcurrentLinkedQueue<Consumer<World>> wishes = new ConcurrentLinkedQueue<>();
    private final CopyOnWriteArraySet<Consumer<byte[]>> watching = new CopyOnWriteArraySet<>();
    private volatile long gpuMillis;
    private volatile Status status = new Status(false, "", "", 0, 0, 0, 0);
    private volatile int speed = 1;
    private volatile boolean open = true;
    private Thread life;

    void start(@Observes StartupEvent event) {
        life = Thread.ofPlatform().name("life").daemon().start(() -> {
            try {
                live();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable e) { // TornadoVM reports a missing GPU as an Error
                LOG.error("the world has ended", e);
                status = new Status(false, String.valueOf(e.getMessage()), "", 0, 0, 0, 0);
            }
        });
    }

    void stop(@Observes ShutdownEvent event) throws InterruptedException {
        open = false;
        if (life != null) {
            life.join(2000);
        }
    }

    private void live() throws Exception {
        long begin = System.nanoTime();
        try (var world = new World(Creatures.NAMES.size(), "/living.safetensors")) {
            world.live(1); // compiles the rule for the GPU; later steps replay it
            String device = JitnnRuntime.backend() != Backend.TORNADO ? "CPU, slowly: jitNN found no GPU" : JitnnRuntime.onMetal() ? "GPU (Metal)" : JitnnRuntime.onCuda() ? "GPU (CUDA)" : "GPU";
            gpuMillis = Start.millis();
            LOG.infof("the cells live on the %s after %d ms", device, (System.nanoTime() - begin) / 1_000_000);
            plantAll(world);
            double millis = 0;
            long steps = 0;
            long next = System.nanoTime();
            while (open) {
                for (var wish = wishes.poll(); wish != null; wish = wishes.poll()) {
                    wish.accept(world);
                }
                if (!watching.isEmpty()) {
                    int count = speed;
                    long start = System.nanoTime();
                    float[] seen = world.live(count);
                    if (count > 0) {
                        double took = (System.nanoTime() - start) / 1e6 / count;
                        millis = millis == 0 ? took : millis + 0.05 * (took - millis);
                        steps += count;
                    }
                    var picture = picture(seen);
                    watching.forEach(page -> page.accept(picture));
                }
                status = new Status(true, "", device, millis, steps, world.creatures(), watching.size());
                next = Math.max(next + FRAME * 1_000_000L, System.nanoTime());
                Thread.sleep(Math.max(1, (next - System.nanoTime()) / 1_000_000));
            }
        }
    }

    static void plantAll(World world) {
        world.clear();
        for (int kind = 0; kind < Creatures.NAMES.size(); kind++) {
            world.plant(kind, 26 + 52 * (kind % 4), 28 + 56 * (kind / 4));
        }
    }

    /** Four bytes for each cell: red, green, blue, alive. */
    private static byte[] picture(float[] planes) {
        int places = planes.length / 4;
        var bytes = new byte[planes.length];
        for (int i = 0; i < places; i++) {
            for (int c = 0; c < 4; c++) {
                bytes[4 * i + c] = (byte) (255 * Math.clamp(planes[c * places + i], 0, 1) + 0.5f);
            }
        }
        return bytes;
    }

    void wish(Consumer<World> wish) {
        if (wishes.size() < 1000) {
            wishes.add(wish);
        }
    }

    /** @param steps in each picture; 0 stops time */
    void speed(int steps) {
        speed = Math.clamp(steps, 0, 4);
    }

    void watch(Consumer<byte[]> page) {
        watching.add(page);
    }

    void leave(Consumer<byte[]> page) {
        watching.remove(page);
    }

    /** From the start of the JVM to the first result of the network; 0 until then. */
    long gpuMillis() {
        return gpuMillis;
    }

    Status status() {
        return status;
    }
}
