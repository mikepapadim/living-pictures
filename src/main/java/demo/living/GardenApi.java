package demo.living;

import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.event.Observes;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.PathParam;
import jakarta.ws.rs.Produces;
import org.eclipse.microprofile.config.inject.ConfigProperty;
import org.jboss.logging.Logger;

@Path("/api")
public class GardenApi {

    public record Server(String version, int java, long pid, long startMillis, int width, int height, List<String> creatures) {
    }

    private static volatile long startMillis;

    @Inject
    Garden garden;

    @ConfigProperty(name = "quarkus.http.port")
    int port;

    void started(@Observes StartupEvent event) {
        startMillis = System.currentTimeMillis() - ManagementFactory.getRuntimeMXBean().getStartTime();
        var log = Logger.getLogger("Quarkus");
        log.infof("Quarkus %s is running on Java %d, started in %d ms", server().version(), server().java(), startMillis);
        log.infof("open http://localhost:%d", port);
    }

    @GET
    @Path("/server")
    public Server server() {
        return new Server(Quarkus.class.getPackage().getImplementationVersion(), Runtime.version().feature(), ProcessHandle.current().pid(), startMillis, World.WIDTH, World.HEIGHT, Creatures.NAMES);
    }

    @GET
    @Path("/status")
    public Garden.Status status() {
        return garden.status();
    }

    @GET
    @Path("/creatures/{name}")
    @Produces("image/png")
    public byte[] creature(@PathParam("name") String name) throws IOException {
        int kind = Math.max(0, Creatures.NAMES.indexOf(name));
        try (var in = GardenApi.class.getResourceAsStream("/creatures/" + Creatures.NAMES.get(kind) + ".png")) {
            return in.readAllBytes();
        }
    }

    /** The code that the page shows. */
    @GET
    @Path("/code")
    public Map<String, String> code() throws IOException {
        return Map.of("rule", source("Cells", "rule"), "world", source("World", "world"), "training", source("Training", "training"));
    }

    /** The part of a source file between two marks. */
    private static String source(String file, String part) throws IOException {
        try (var in = GardenApi.class.getResourceAsStream("/code/" + file + ".java")) {
            String source = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            source = source.substring(source.indexOf('\n', source.indexOf("// tag::" + part)) + 1, source.indexOf("// end::" + part));
            return source.stripTrailing().stripIndent();
        }
    }
}
