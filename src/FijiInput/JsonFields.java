package FijiInput;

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
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/**
 * @brief Reads named values from the top-level object of a run configuration.
 *
 * Each typed accessor consumes one required field. After reading the fields
 * that apply to the selected image and outputs, call requireAllConsumed() to
 * catch misspellings and settings supplied for a different mode.
 */
final class JsonFields {
    /** Fields still available to the reader, in file order for diagnostics. */
    private final Map<String, JsonValue> remaining = new LinkedHashMap<>();
    /** Parent directory of the JSON file, used to resolve relative paths. */
    private final Path directory;

    /**
     * @brief Opens a UTF-8 configuration and indexes its top-level fields.
     * @param file Path to the JSON file.
     * @return A reader with all top-level fields available.
     * @throws IOException If the file cannot be opened or read.
     * @throws IllegalArgumentException If the JSON is malformed, the root is
     *         not an object, or a field name appears more than once.
     */
    static JsonFields read(Path file) throws IOException {
        try (Reader reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            JsonValue value = Json.parse(reader);
            if (!value.isObject()) {
                throw new IllegalArgumentException("Expected a JSON object.");
            }
            return new JsonFields(value.asObject(), file.toAbsolutePath().getParent());
        } catch (ParseException ex) {
            throw new IllegalArgumentException("Invalid JSON: " + ex.getMessage(), ex);
        }
    }

    /**
     * @brief Indexes members by name for lookup in any order.
     * @param object Parsed top-level configuration object.
     * @param directory Absolute path to the directory containing the file.
     * @throws IllegalArgumentException If two members have the same name.
     */
    private JsonFields(JsonObject object, Path directory) {
        this.directory = directory;
        for (JsonObject.Member member : object) {
            if (remaining.put(member.getName(), member.getValue()) != null) {
                throw new IllegalArgumentException("Duplicate field: " + member.getName());
            }
        }
    }

    /**
     * @brief Removes a required field from the set of unread fields.
     * @param name Exact JSON member name.
     * @return The supplied JSON value, including an explicit JSON null.
     * @throws IllegalArgumentException If the field is missing or already read.
     */
    private JsonValue take(String name) {
        JsonValue value = remaining.remove(name);
        if (value == null) {
            throw new IllegalArgumentException("Missing field: " + name);
        }
        return value;
    }

    /**
     * @brief Reads a string while preserving spaces in directory names.
     * @param name Required string field.
     * @return The original string, including any surrounding whitespace.
     * @throws IllegalArgumentException If missing, blank, or a different type.
     */
    String string(String name) {
        JsonValue value = take(name);
        if (!value.isString() || value.asString().trim().isEmpty()) {
            throw new IllegalArgumentException(name + " must be a nonempty string.");
        }
        return value.asString();
    }

    /**
     * @brief Reads a case-sensitive enum constant by name.
     * @tparam E Enumeration defining the available choices.
     * @param name Required string field.
     * @param type Class containing the allowed constants.
     * @return The matching constant.
     * @throws IllegalArgumentException If the field is missing or its value is invalid.
     */
    <E extends Enum<E>> E choice(String name, Class<E> type) {
        String value = string(name);
        try {
            return Enum.valueOf(type, value);
        } catch (IllegalArgumentException ex) {
            throw new IllegalArgumentException(name + " must be one of " + Arrays.toString(type.getEnumConstants()));
        }
    }

    /**
     * @brief Resolves a path relative to the JSON file.
     * @param name Required path field.
     * @return The normalized absolute path.
     * @throws IllegalArgumentException If the field is missing or the value is not a valid path string.
     */
    Path path(String name) {
        return directory.resolve(string(name)).normalize();
    }

    /**
     * @brief Reads an optional path relative to the JSON file.
     * @param name Optional path field.
     * @return The resolved path, or empty when omitted or set to null.
     * @throws IllegalArgumentException If the supplied value is not a valid path string.
     */
    Optional<Path> optionalPath(String name) {
        return absentOrNull(name) ? Optional.empty() : Optional.of(path(name));
    }

    /**
     * @brief Reads a JSON boolean literal.
     * @param name Required boolean field.
     * @return The supplied true or false value.
     * @throws IllegalArgumentException If the field is missing or is not a boolean.
     */
    boolean bool(String name) {
        JsonValue value = take(name);
        if (!value.isBoolean()) {
            throw new IllegalArgumentException(name + " must be true or false.");
        }
        return value.asBoolean();
    }

    /**
     * @brief Reads an exact whole number within a field's allowed range.
     * @param name Required numeric field.
     * @param minimum Inclusive lower bound.
     * @return The exact integer, up to Integer.MAX_VALUE.
     * @throws IllegalArgumentException If missing, nonnumeric, fractional, or out of range.
     */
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

    /**
     * @brief Reads an integer when its setting applies to this run.
     * @param name JSON field name.
     * @param minimum Inclusive lower bound.
     * @param enabled Whether the setting is required.
     * @return The value when enabled, otherwise empty. An inapplicable field
     *         stays unread for requireAllConsumed() to report.
     * @throws IllegalArgumentException If an enabled field is missing or invalid.
     */
    Optional<Integer> integerIf(String name, int minimum, boolean enabled) {
        return enabled ? Optional.of(integer(name, minimum)) : Optional.empty();
    }

    /**
     * @brief Reads a strictly positive, finite number for a scale factor.
     * @param name Required numeric field.
     * @return Its value as a double.
     * @throws IllegalArgumentException If missing, nonnumeric, or outside that range.
     */
    double positiveNumber(String name) {
        JsonValue value = take(name);
        double number = value.isNumber() ? value.asDouble() : Double.NaN;
        if (!Double.isFinite(number) || number <= 0) {
            throw new IllegalArgumentException(name + " must be a finite positive number.");
        }
        return number;
    }

    /**
     * @brief Tests for an omitted or explicitly null optional field.
     * @param name Optional field to inspect.
     * @return True for an absent field or an explicit null. A null is consumed.
     *         False leaves the supplied value available to a typed accessor.
     */
    private boolean absentOrNull(String name) {
        JsonValue value = remaining.get(name);
        if (value != null && !value.isNull()) {
            return false;
        }
        remaining.remove(name);
        return true;
    }

    /**
     * @brief Checks that the configuration used every supplied field.
     * @throws IllegalArgumentException If any unknown or inapplicable keys remain.
     */
    void requireAllConsumed() {
        if (!remaining.isEmpty()) {
            throw new IllegalArgumentException("Unknown or inapplicable fields: " + remaining.keySet());
        }
    }
}
