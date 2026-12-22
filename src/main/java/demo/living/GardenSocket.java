package demo.living;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

import io.quarkus.websockets.next.OnClose;
import io.quarkus.websockets.next.OnOpen;
import io.quarkus.websockets.next.OnTextMessage;
import io.quarkus.websockets.next.WebSocket;
import io.quarkus.websockets.next.WebSocketConnection;
import io.vertx.core.buffer.Buffer;
import jakarta.inject.Inject;

/** Sends the world to the page, picture after picture, and takes what the page does to it. */
@WebSocket(path = "/world")
public class GardenSocket {

    private static final Map<String, Consumer<byte[]>> PAGES = new ConcurrentHashMap<>();

    @Inject
    Garden garden;

    @OnOpen
    void open(WebSocketConnection connection) {
        var busy = new AtomicBoolean();
        Consumer<byte[]> page = picture -> {
            if (busy.compareAndSet(false, true)) { // a slow page misses some
                connection.sendBinary(Buffer.buffer(picture)).subscribe().with(done -> busy.set(false), failed -> busy.set(false));
            }
        };
        PAGES.put(connection.id(), page);
        garden.watch(page);
    }

    @OnClose
    void close(WebSocketConnection connection) {
        var page = PAGES.remove(connection.id());
        if (page != null) {
            garden.leave(page);
        }
    }

    /** plant kind x y, cut x y radius, speed steps, clear, or all. Places are in cells. */
    @OnTextMessage
    void act(String message) {
        try {
            var act = act(message.split(" "));
            if (act != null) {
                garden.wish(act);
            }
        } catch (NumberFormatException | ArrayIndexOutOfBoundsException e) {
            // not something that can be done
        }
    }

    private Consumer<World> act(String[] word) {
        switch (word[0]) {
            case "plant" -> {
                int kind = Math.clamp(Integer.parseInt(word[1]), 0, Creatures.NAMES.size() - 1);
                int x = Math.clamp(Integer.parseInt(word[2]), 1, World.WIDTH - 2);
                int y = Math.clamp(Integer.parseInt(word[3]), 1, World.HEIGHT - 2);
                return world -> world.plant(kind, x, y);
            }
            case "cut" -> {
                float x = Float.parseFloat(word[1]);
                float y = Float.parseFloat(word[2]);
                float radius = Math.min(40, Float.parseFloat(word[3]));
                return world -> world.cut(x, y, radius);
            }
            case "speed" -> garden.speed(Integer.parseInt(word[1]));
            case "clear" -> {
                return World::clear;
            }
            case "all" -> {
                return Garden::plantAll;
            }
            default -> {
            }
        }
        return null;
    }
}
