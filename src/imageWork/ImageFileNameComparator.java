package imageWork;

import java.io.File;
import java.util.Comparator;

/**
 * @brief Orders image files by basename for assembly into a slice stack.
 *
 * Compare names from left to right. When both names have an ASCII digit at
 * the current position, compare the entire digit runs as unsigned integers.
 * Comparing significant lengths and then digits handles even very long runs.
 * All other characters follow Java's case-sensitive UTF-16 ordering.
 *
 * Equal numeric values defer to the rest of the name. If the names differ
 * only in zero padding, the original spelling breaks the tie.
 *
 * @par Examples
 * - @c slice2.tif precedes @c slice10.tif.
 * - @c frame02_z2.tif precedes @c frame2_z10.tif because the second run decides.
 * - @c slice02.tif precedes @c slice2.tif when the original spelling decides.
 */
final class ImageFileNameComparator implements Comparator<File> {

    /**
     * @brief Compares the basenames of two files, including their extensions.
     * @param firstFile First file to compare.
     * @param secondFile Second file to compare.
     * @return A negative value, zero, or a positive value if the first name
     *         sorts before, equals, or sorts after the second name.
     */
    @Override
    public int compare(File firstFile, File secondFile) {
        String first = firstFile.getName();
        String second = secondFile.getName();
        int order = compareNamesNaturally(first, second);
        return order != 0 ? order : first.compareTo(second);
    }

    /**
     * @brief Compares corresponding characters or digit runs until an order is known.
     * @param first First basename.
     * @param second Second basename.
     * @return Relative order, with zero padding ignored.
     */
    private static int compareNamesNaturally(String first, String second) {
        int left = 0;
        int right = 0;
        while (left < first.length() && right < second.length()) {
            int order;
            if (isAsciiDigit(first.charAt(left)) && isAsciiDigit(second.charAt(right))) {
                int leftEnd = endOfDigits(first, left);
                int rightEnd = endOfDigits(second, right);
                order = compareDigitRuns(first.substring(left, leftEnd), second.substring(right, rightEnd));
                left = leftEnd;
                right = rightEnd;
            } else {
                order = Character.compare(first.charAt(left), second.charAt(right));
                left++;
                right++;
            }
            if (order != 0) {
                return order;
            }
        }
        return Integer.compare(first.length() - left, second.length() - right);
    }

    /**
     * @brief Orders unsigned integers by significant length, then by their digits.
     * @param first First run of ASCII digits.
     * @param second Second run of ASCII digits.
     * @return Numeric order, including zero for differently padded equal values.
     */
    private static int compareDigitRuns(String first, String second) {
        String left = significantDigits(first);
        String right = significantDigits(second);
        int lengthOrder = Integer.compare(left.length(), right.length());
        return lengthOrder != 0 ? lengthOrder : left.compareTo(right);
    }

    /**
     * @brief Finds the exclusive end of a digit run.
     * @param name Filename being scanned.
     * @param index Index of the first digit.
     * @return Index after the last digit, possibly the length of the name.
     */
    private static int endOfDigits(String name, int index) {
        while (index < name.length() && isAsciiDigit(name.charAt(index))) {
            index++;
        }
        return index;
    }

    /**
     * @brief Removes leading zeros for a significant-length comparison.
     * @param digits A nonempty run of ASCII digits.
     * @return The suffix beginning at the first nonzero digit, or an empty string for zero.
     */
    private static String significantDigits(String digits) {
        int start = 0;
        while (start < digits.length() && digits.charAt(start) == '0') {
            start++;
        }
        return digits.substring(start);
    }

    /**
     * @brief Tests whether a character belongs to a numeric run.
     * @param character UTF-16 code unit from a filename.
     * @return True for the ASCII characters 0 through 9.
     */
    private static boolean isAsciiDigit(char character) {
        return character >= '0' && character <= '9';
    }

}
