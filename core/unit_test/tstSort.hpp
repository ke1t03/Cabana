/****************************************************************************
 * Copyright (c) 2018-2023 by the Cabana authors                            *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the Cabana library. Cabana is distributed under a   *
 * BSD 3-clause license. For the licensing terms see the LICENSE file in    *
 * the top-level directory.                                                 *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#include <Cabana_AoSoA.hpp>
#include <Cabana_Sort.hpp>

#include <Kokkos_Core.hpp>

#include <gtest/gtest.h>

#include <limits>

namespace Test
{
//---------------------------------------------------------------------------//
void testSortByKey()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create a Kokkos view for the keys.
    using KeyViewType = Kokkos::View<int*, typename AoSoA_t::memory_space>;
    KeyViewType keys( "keys", num_data );

    // Create the AoSoA data and keys. Create the data in reverse order so we
    // can see that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;

            keys( p ) = reverse_index;
        } );

    // Sort the aosoa by keys.
    auto binning_data = Cabana::sortByKey( keys );
    Cabana::permute( binning_data, aosoa );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_permute( p ) = binning_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );

    // Check the result of the sort.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( v1_mirror( p ), p );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), p + i + j );

        EXPECT_EQ( bin_permute_mirror( p ), (unsigned)reverse_index );
    }
}

//---------------------------------------------------------------------------//
void testBinByKey()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create a Kokkos view for the keys.
    using KeyViewType = Kokkos::View<int*, typename AoSoA_t::memory_space>;
    KeyViewType keys( "keys", num_data );

    // Create the AoSoA data and keys. Create the data in reverse order so we
    // can see that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;

            keys( p ) = reverse_index;
        } );
    Kokkos::fence();

    // Bin the aosoa by keys. Use one bin per data point to effectively make
    // this a sort.
    auto bin_data = Cabana::binByKey( keys, num_data - 1 );
    Cabana::permute( bin_data, aosoa );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_offset( "bin_offset",
                                                          aosoa.size() );
    Kokkos::View<int*, TEST_MEMSPACE> bin_size( "bin_size", aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_size( p ) = bin_data.binSize( p );
            bin_offset( p ) = bin_data.binOffset( p );
            bin_permute( p ) = bin_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );
    auto bin_offset_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_offset );
    auto bin_size_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_size );

    // Check the result of the sort.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );
    EXPECT_EQ( bin_data.numBin(), num_data );
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( v1_mirror( p ), p );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), p + i + j );

        EXPECT_EQ( bin_size_mirror( p ), 1 );
        EXPECT_EQ( bin_offset_mirror( p ), std::size_t( p ) );
        EXPECT_EQ( bin_permute_mirror( p ), reverse_index );
    }
}

//---------------------------------------------------------------------------//
void testSortBySlice()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create the AoSoA data. Create the data in reverse order so we can see
    // that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;
        } );
    Kokkos::fence();

    // Sort the aosoa by the 1D member.
    auto binning_data = Cabana::sortByKey( Cabana::slice<1>( aosoa ) );
    Cabana::permute( binning_data, aosoa );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_permute( p ) = binning_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );

    // Check the result of the sort.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( v1_mirror( p ), p );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), p + i + j );

        EXPECT_EQ( bin_permute_mirror( p ), (unsigned)reverse_index );
    }
}

//---------------------------------------------------------------------------//
void testSortBySliceDataOnly()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create the AoSoA data. Create the data in reverse order so we can see
    // that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;
        } );
    Kokkos::fence();

    // Sort the aosoa by the 1D member.
    auto binning_data = Cabana::sortByKey( Cabana::slice<1>( aosoa ) );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_permute( p ) = binning_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );

    // Check that the data didn't get sorted and the permutation vector is
    // correct.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), reverse_index + i );

        EXPECT_EQ( v1_mirror( p ), reverse_index );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), reverse_index + i + j );

        EXPECT_EQ( bin_permute_mirror( p ), (unsigned)reverse_index );
    }
}

//---------------------------------------------------------------------------//
void testBinBySlice()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create the AoSoA data. Create the data in reverse order so we can see
    // that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;
        } );
    Kokkos::fence();

    // Bin the aosoa by the 1D member. Use one bin per data point to
    // effectively make this a sort.
    auto bin_data = Cabana::binByKey( Cabana::slice<1>( aosoa ), num_data - 1 );
    Cabana::permute( bin_data, aosoa );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_offset( "bin_offset",
                                                          aosoa.size() );
    Kokkos::View<int*, TEST_MEMSPACE> bin_size( "bin_size", aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_size( p ) = bin_data.binSize( p );
            bin_offset( p ) = bin_data.binOffset( p );
            bin_permute( p ) = bin_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );
    auto bin_offset_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_offset );
    auto bin_size_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_size );

    // Check the result of the sort.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );
    EXPECT_EQ( bin_data.numBin(), num_data );
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( v1_mirror( p ), p );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), p + i + j );

        EXPECT_EQ( bin_size_mirror( p ), 1 );
        EXPECT_EQ( bin_offset_mirror( p ), std::size_t( p ) );
        EXPECT_EQ( bin_permute_mirror( p ), reverse_index );
    }
}

//---------------------------------------------------------------------------//
void testBinBySliceDataOnly()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create the AoSoA data. Create the data in reverse order so we can see
    // that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;
        } );
    Kokkos::fence();

    // Bin the aosoa by the 1D member. Use one bin per data point to
    // effectively make this a sort. Don't actually move the particle data
    // though - just create the binning data.
    auto bin_data = Cabana::binByKey( Cabana::slice<1>( aosoa ), num_data - 1 );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_offset( "bin_offset",
                                                          aosoa.size() );
    Kokkos::View<int*, TEST_MEMSPACE> bin_size( "bin_size", aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_size( p ) = bin_data.binSize( p );
            bin_offset( p ) = bin_data.binOffset( p );
            bin_permute( p ) = bin_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );
    auto bin_offset_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_offset );
    auto bin_size_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_size );

    // Check the result of the sort. Make sure nothing moved except the
    // binning data.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );
    EXPECT_EQ( bin_data.numBin(), num_data );
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), reverse_index + i );

        EXPECT_EQ( v1_mirror( p ), reverse_index );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), reverse_index + i + j );

        EXPECT_EQ( bin_size_mirror( p ), 1 );
        EXPECT_EQ( bin_offset_mirror( p ), std::size_t( p ) );
        EXPECT_EQ( bin_permute_mirror( p ), reverse_index );
    }
}

//---------------------------------------------------------------------------//
void testSortByKeySlice()
{
    // Data dimensions.
    const int dim_1 = 3;
    const int dim_2 = 2;

    // Declare data types.
    using DataTypes =
        Cabana::MemberTypes<float[dim_1], int, double[dim_1][dim_2]>;

    // Declare the AoSoA type.
    using AoSoA_t = Cabana::AoSoA<DataTypes, TEST_MEMSPACE>;

    // Create an AoSoA.
    int num_data = 3453;
    AoSoA_t aosoa( "aosoa", num_data );

    // Create a Kokkos view for the keys.
    using KeyViewType = Kokkos::View<int*, typename AoSoA_t::memory_space>;
    KeyViewType keys( "keys", num_data );

    // Create the AoSoA data and keys. Create the data in reverse order so we
    // can see that it is sorted.
    auto v0 = Cabana::slice<0>( aosoa );
    auto v1 = Cabana::slice<1>( aosoa );
    auto v2 = Cabana::slice<2>( aosoa );
    Kokkos::parallel_for(
        "fill", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            int reverse_index = aosoa.size() - p - 1;

            for ( int i = 0; i < dim_1; ++i )
                v0( p, i ) = reverse_index + i;

            v1( p ) = reverse_index;

            for ( int i = 0; i < dim_1; ++i )
                for ( int j = 0; j < dim_2; ++j )
                    v2( p, i, j ) = reverse_index + i + j;

            keys( p ) = reverse_index;
        } );

    // Sort slice 1 by keys.
    auto binning_data = Cabana::sortByKey( keys );
    Cabana::permute( binning_data, v0 );

    // Copy the bin data so we can check it.
    Kokkos::View<std::size_t*, TEST_MEMSPACE> bin_permute( "bin_permute",
                                                           aosoa.size() );
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_permute( p ) = binning_data.permutation( p );
        } );
    Kokkos::fence();
    auto bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );

    // Check the result of the sort.
    auto mirror =
        Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    auto v0_mirror = Cabana::slice<0>( mirror );
    auto v1_mirror = Cabana::slice<1>( mirror );
    auto v2_mirror = Cabana::slice<2>( mirror );

    // Check the result of the slice 1 sort.
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        // Slice 1 particles should be reversed.
        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( bin_permute_mirror( p ), (unsigned)reverse_index );
    }
    // Other slices should be unchanged.
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        EXPECT_EQ( v1_mirror( p ), reverse_index );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), reverse_index + i + j );
    }

    // Sort slice 2 by keys.
    Cabana::permute( binning_data, v1 );

    // Copy the bin data so we can check it.
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_permute( p ) = binning_data.permutation( p );
        } );
    Kokkos::fence();
    bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );

    // Check the result of the sort.
    mirror = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    v0_mirror = Cabana::slice<0>( mirror );
    v1_mirror = Cabana::slice<1>( mirror );
    v2_mirror = Cabana::slice<2>( mirror );

    // Check the result of the slice 2 sort (slice 1 already done).
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        // Slice 1 & 2 particles should be reversed.
        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( v1_mirror( p ), p );

        EXPECT_EQ( bin_permute_mirror( p ), (unsigned)reverse_index );
    }
    // Other slice should be unchanged.
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), reverse_index + i + j );
    }

    // Sort slice 3 by keys.
    Cabana::permute( binning_data, v2 );

    // Copy the bin data so we can check it.
    Kokkos::parallel_for(
        "copy bin data", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, aosoa.size() ),
        KOKKOS_LAMBDA( const int p ) {
            bin_permute( p ) = binning_data.permutation( p );
        } );
    Kokkos::fence();
    bin_permute_mirror =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), bin_permute );

    // Check the result of the sort.
    mirror = Cabana::create_mirror_view_and_copy( Kokkos::HostSpace(), aosoa );
    v0_mirror = Cabana::slice<0>( mirror );
    v1_mirror = Cabana::slice<1>( mirror );
    v2_mirror = Cabana::slice<2>( mirror );

    // Check the result of the slice 3 sort (slices 1-2 already done).
    for ( std::size_t p = 0; p < aosoa.size(); ++p )
    {
        int reverse_index = aosoa.size() - p - 1;

        // All slice particles should be reversed.
        for ( int i = 0; i < dim_1; ++i )
            EXPECT_EQ( v0_mirror( p, i ), p + i );

        EXPECT_EQ( v1_mirror( p ), p );

        for ( int i = 0; i < dim_1; ++i )
            for ( int j = 0; j < dim_2; ++j )
                EXPECT_EQ( v2_mirror( p, i, j ), p + i + j );

        EXPECT_EQ( bin_permute_mirror( p ), (unsigned)reverse_index );
    }
}

//---------------------------------------------------------------------------//
// RUN TESTS
//---------------------------------------------------------------------------//
TEST( Sort, SortByKey ) { testSortByKey(); }

//---------------------------------------------------------------------------//
TEST( Sort, BinByKey ) { testBinByKey(); }

//---------------------------------------------------------------------------//
TEST( Sort, SortByMember ) { testSortBySlice(); }

//---------------------------------------------------------------------------//
TEST( Sort, SortByMemberDataOnly ) { testSortBySliceDataOnly(); }

//---------------------------------------------------------------------------//
TEST( Sort, BinByMember ) { testBinBySlice(); }

//---------------------------------------------------------------------------//
TEST( Sort, BinByMemberDataOnly ) { testBinBySliceDataOnly(); }

//---------------------------------------------------------------------------//
TEST( Sort, SortByKeySlice ) { testSortByKeySlice(); }

//---------------------------------------------------------------------------//
TEST( Sort, SortAndBinByKeyWithComparator )
{
    Kokkos::View<int*, TEST_MEMSPACE> keys( "keys", 4 );
    auto host = Kokkos::create_mirror_view( keys );
    host( 0 ) = 3;
    host( 1 ) = 2;
    host( 2 ) = 1;
    host( 3 ) = 0;
    Kokkos::deep_copy( keys, host );

    Kokkos::BinOp1D<decltype( keys )> comparator( 3, 0, 3 );
    auto sorted = Cabana::sortByKeyWithComparator( keys, comparator );
    auto binned = Cabana::binByKeyWithComparator( keys, comparator );
    auto sorted_subset =
        Cabana::sortByKeyWithComparator( keys, comparator, 1, 3 );
    auto binned_subset =
        Cabana::binByKeyWithComparator( keys, comparator, 1, 3 );

    Cabana::permute( sorted_subset, keys );
    Kokkos::deep_copy( host, keys );
    EXPECT_EQ( host( 0 ), 3 );
    EXPECT_EQ( host( 1 ), 1 );
    EXPECT_EQ( host( 2 ), 2 );
    EXPECT_EQ( host( 3 ), 0 );

    Cabana::permute( binned_subset, keys );
    Cabana::permute( sorted, keys );
    Kokkos::deep_copy( host, keys );
    for ( int i = 0; i < 4; ++i )
        EXPECT_EQ( host( i ), i );

    Cabana::permute( binned, keys );
    Kokkos::deep_copy( host, keys );
    for ( int i = 0; i < 4; ++i )
        EXPECT_EQ( host( i ), 3 - i );
}

//---------------------------------------------------------------------------//
void testEqualFloatingPointKeys()
{
    Kokkos::View<double*, TEST_MEMSPACE> keys( "keys", 3 );
    Kokkos::deep_copy( keys, 2.0 );

    auto sorted = Cabana::sortByKey( keys, 1, 2 );
    auto binned = Cabana::binByKey( keys, 2 );

    EXPECT_EQ( sorted.rangeBegin(), 1u );
    EXPECT_EQ( sorted.rangeEnd(), 2u );
    ASSERT_EQ( binned.numBin(), 3 );

    Kokkos::View<std::size_t[4], TEST_MEMSPACE> result( "result" );
    Kokkos::parallel_for(
        "check equal keys", Kokkos::RangePolicy<TEST_EXECSPACE>( 0, 1 ),
        KOKKOS_LAMBDA( const int ) {
            result( 0 ) = sorted.permutation( 0 );
            result( 1 ) = binned.binSize( 0 );
            result( 2 ) = binned.binSize( 1 );
            result( 3 ) = binned.binOffset( 2 );
        } );
    auto host =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), result );
    EXPECT_EQ( host( 0 ), 1u );
    EXPECT_EQ( host( 1 ), 3u );
    EXPECT_EQ( host( 2 ), 0u );
    EXPECT_EQ( host( 3 ), 3u );
}

//---------------------------------------------------------------------------//
TEST( Sort, EqualFloatingPointKeys ) { testEqualFloatingPointKeys(); }

//---------------------------------------------------------------------------//
TEST( Sort, ExtremeFloatingPointRanges )
{
    Kokkos::View<double*, TEST_MEMSPACE> keys( "keys", 4 );
    auto host = Kokkos::create_mirror_view( keys );
    const double largest = std::numeric_limits<double>::max();
    const double small = std::numeric_limits<double>::min() / 8;

    for ( const double range : { largest, small } )
    {
        host( 0 ) = range;
        host( 1 ) = -range;
        host( 2 ) = range / 2;
        host( 3 ) = 0;
        Kokkos::deep_copy( keys, host );

        auto sorted = Cabana::sortByKey( keys );
        Cabana::permute( sorted, keys );
        Kokkos::deep_copy( host, keys );
        EXPECT_EQ( host( 0 ), -range );
        EXPECT_EQ( host( 1 ), 0 );
        EXPECT_EQ( host( 2 ), range / 2 );
        EXPECT_EQ( host( 3 ), range );
    }
}

//---------------------------------------------------------------------------//

} // end namespace Test
