package fijiPlugin;

import com.eclipsesource.json.Json;
import com.eclipsesource.json.JsonObject;
import com.eclipsesource.json.JsonValue;
import com.eclipsesource.json.ParseException;
import java.io.IOException;
import java.io.Reader;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/** @brief Reads named, typed fields from one standalone JSON configuration. */
final class JsonFields {
    private final Map<String, JsonValue> remaining = new LinkedHashMap<>();

    /** @brief Reads a UTF-8 JSON object and rejects duplicate field names. */
    static JsonFields read(Path file) throws IOException {
        try (Reader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            JsonValue value = Json.parse(reader);
            if (!value.isObject()) {
                throw new IllegalArgumentException("Expected a JSON object.");
            }
            return new JsonFields(value.asObject());
        } catch (ParseException ex) {
            throw new IllegalArgumentException("Invalid JSON: " + ex.getMessage(), ex);
        }
    }

    private JsonFields(JsonObject object) {
        for (JsonObject.Member member : object) {
            if (remaining.put(member.getName(), member.getValue()) != null) {
                throw new IllegalArgumentException("Duplicate field: " + member.getName());
            }
        }
    }

    private JsonValue take(String name) {
        JsonValue value = remaining.remove(name);
        if (value == null) {
            throw new IllegalArgumentException("Missing field: " + name);
        }
        return value;
    }

    /** @brief Reads a nonempty JSON string. */
    String string(String name) {
        JsonValue value = take(name);
        if (!value.isString() || value.asString().trim().isEmpty()) {
            throw new IllegalArgumentException(name + " must be a nonempty string.");
        }
        return value.asString();
    }

    /** @brief Reads a boolean literal. */
    boolean bool(String name) {
        JsonValue value = take(name);
        if (!value.isBoolean()) {
            throw new IllegalArgumentException(name + " must be true or false.");
        }
        return value.asBoolean();
    }

    /** @brief Reads a whole number in the supported integer range. */
    int integer(String name, int minimum) {
        JsonValue value = take(name);
        if (value.isNumber()) {
            try {
                int result = new BigDecimal(value.toString()).intValueExact();
                if (result >= minimum) {
                    return result;
                }
            } catch (ArithmeticException | NumberFormatException ex) {
                // Report the same field-specific error for fractional and out-of-range values.
            }
        }
        throw new IllegalArgumentException(name + " must be an integer >= " + minimum + ".");
    }

    /** @brief Reads a finite positive number, such as a relative voxel spacing. */
    double positiveNumber(String name) {
        JsonValue value = take(name);
        double number = value.isNumber() ? value.asDouble() : Double.NaN;
        if (!Double.isFinite(number) || number <= 0) {
            throw new IllegalArgumentException(name + " must be a finite positive number.");
        }
        return number;
    }

    /** @brief Consumes an omitted or explicitly null optional field. */
    boolean absentOrNull(String name) {
        JsonValue value = remaining.get(name);
        if (value != null && !value.isNull()) {
            return false;
        }
        remaining.remove(name);
        return true;
    }

    /** @brief Rejects unsupported keys, including settings inapplicable to this run. */
    void requireAllConsumed() {
        if (!remaining.isEmpty()) {
            throw new IllegalArgumentException("Unknown or inapplicable fields: " + remaining.keySet());
        }
    }
}
